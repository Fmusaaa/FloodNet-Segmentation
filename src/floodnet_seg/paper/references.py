"""Verifikasi referensi (PRD §14): metadata resmi dari Crossref, format IEEE, dan cek aturan template AICT.

Alurnya: penulis mengkurasi ``docs/paper/referensi.yaml`` (DOI + bagian naskah + klaim yang dirujuk + cara
klaim dicek). Skrip ``scripts/verify_references.py`` mengambil metadata Crossref untuk tiap DOI, menyusun
daftar IEEE, lalu menghitung aturan (jumlah, porsi jurnal, porsi jurnal terbaru, sitasi diri).
Rujukan tanpa DOI (buku lama, perangkat lunak) ditulis manual dan ditandai "manual".

Fungsi di sini murni (tanpa jaringan) kecuali :func:`fetch_crossref`, supaya bisa diuji pytest.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CROSSREF_WORKS = "https://api.crossref.org/works/"
JOURNAL_TYPE = "journal-article"
CONFERENCE_TYPE = "proceedings-article"
MONTHS = ("Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.", "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec.")
# Jenis entri manual (tanpa Crossref) -> diperlakukan sebagai jurnal atau bukan dalam hitungan aturan.
MANUAL_KINDS = {"journal": JOURNAL_TYPE, "conference": CONFERENCE_TYPE, "book": "book", "software": "software",
                "preprint": "posted-content", "dataset": "dataset"}


class ReferenceError(ValueError):
    """Daftar rujukan tidak valid."""


@dataclass(frozen=True)
class PaperConfig:
    list_path: Path
    verified_path: Path
    check_report_path: Path
    cache_path: Path
    min_count: int
    min_journal_share: float
    min_recent_journal_share: float
    recent_from: int
    recent_to: int
    max_self_citation_share: float
    max_authors_before_et_al: int
    request_timeout_s: int
    user_agent: str
    self_authors: tuple[str, ...]


def load_paper_config(config_dir: Path, root: Path) -> PaperConfig:
    with (config_dir / "paper.yaml").open(encoding="utf-8") as fh:
        r = yaml.safe_load(fh)["references"]
    return PaperConfig(
        list_path=root / r["list"], verified_path=root / r["verified"], check_report_path=root / r["check_report"],
        cache_path=root / r["cache"], min_count=int(r["min_count"]), min_journal_share=float(r["min_journal_share"]),
        min_recent_journal_share=float(r["min_recent_journal_share"]), recent_from=int(r["recent_from"]),
        recent_to=int(r["recent_to"]), max_self_citation_share=float(r["max_self_citation_share"]),
        max_authors_before_et_al=int(r["max_authors_before_et_al"]), request_timeout_s=int(r["request_timeout_s"]),
        user_agent=str(r["user_agent"]), self_authors=tuple(r.get("self_authors") or ()),
    )


@dataclass(frozen=True)
class RefEntry:
    """Satu baris kurasi penulis."""
    key: str
    section: str                 # bagian naskah tempat dirujuk, mis. "2.1"
    claim: str                   # untuk apa dirujuk (klaim yang harus cocok dengan isi paper)
    checked: str                 # bagaimana klaim dicek: "teks lengkap", "abstrak", ...
    doi: str | None = None
    title: str | None = None     # judul yang diharapkan penulis; dicocokkan dengan Crossref (menangkap DOI salah)
    manual: str | None = None    # entri IEEE manual bila tanpa DOI di Crossref
    kind: str | None = None      # jenis entri manual (lihat MANUAL_KINDS)
    year: int | None = None      # tahun entri manual


@dataclass(frozen=True)
class Record:
    """Metadata yang dipakai untuk format IEEE dan hitungan aturan."""
    key: str
    type: str
    title: str
    authors: tuple[tuple[str, str], ...]   # (nama depan, nama keluarga)
    container: str
    volume: str | None
    issue: str | None
    page: str | None
    article_number: str | None
    year: int
    month: int | None
    doi: str | None
    manual: str | None = None


def load_entries(path: Path) -> list[RefEntry]:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    entries, seen_doi = [], set()
    for key, item in raw.items():
        if not isinstance(item, dict):
            raise ReferenceError(f"{key}: isi harus mapping")
        missing = [k for k in ("section", "claim", "checked") if not item.get(k)]
        if missing:
            raise ReferenceError(f"{key}: kunci wajib hilang: {missing}")
        doi = str(item["doi"]).lower().strip() if item.get("doi") else None
        if doi is None and not item.get("manual"):
            raise ReferenceError(f"{key}: butuh 'doi' atau 'manual'")
        if doi and not item.get("manual") and not item.get("title"):
            raise ReferenceError(f"{key}: entri ber-DOI butuh 'title' (judul yang diharapkan)")
        if item.get("manual") and (item.get("kind") not in MANUAL_KINDS or not item.get("year")):
            raise ReferenceError(f"{key}: entri manual butuh 'kind' {sorted(MANUAL_KINDS)} dan 'year'")
        if doi and doi in seen_doi:
            raise ReferenceError(f"{key}: DOI ganda {doi}")
        if doi:
            seen_doi.add(doi)
        entries.append(RefEntry(key=str(key), section=str(item["section"]), claim=" ".join(str(item["claim"]).split()),
                                checked=str(item["checked"]), doi=doi, title=item.get("title"),
                                manual=item.get("manual"),
                                kind=item.get("kind"), year=item.get("year")))
    return entries


def fetch_crossref(doi: str, cfg: PaperConfig, cache: dict[str, Any]) -> dict[str, Any]:
    """Tanggapan Crossref untuk satu DOI (pakai cache bila ada). Satu-satunya fungsi yang memakai jaringan."""
    if doi in cache:
        return cache[doi]
    url = CROSSREF_WORKS + urllib.parse.quote(doi, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": cfg.user_agent})
    with urllib.request.urlopen(req, timeout=cfg.request_timeout_s) as resp:
        message = json.load(resp)["message"]
    cache[doi] = message
    return message


def _text(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return " ".join(html.unescape(str(value or "")).split())


def record_from_crossref(key: str, msg: dict[str, Any]) -> Record:
    parts = (msg.get("published-print") or msg.get("published-online") or msg.get("issued") or {}).get("date-parts")
    year = int(parts[0][0]) if parts and parts[0] and parts[0][0] else int(msg["issued"]["date-parts"][0][0])
    month = int(parts[0][1]) if parts and len(parts[0]) > 1 else None
    authors = tuple((a.get("given", ""), a.get("family", a.get("name", ""))) for a in msg.get("author", []))
    container = _text(msg.get("container-title"))
    if msg.get("type") == "book-chapter" and not container:
        container = _text(msg.get("publisher"))
    return Record(
        key=key, type=msg.get("type", ""), title=_text(msg.get("title")), authors=authors, container=container,
        volume=msg.get("volume"), issue=msg.get("issue"), page=msg.get("page"),
        article_number=msg.get("article-number"), year=year, month=month, doi=str(msg.get("DOI", "")).lower(),
    )


def record_from_manual(entry: RefEntry) -> Record:
    return Record(key=entry.key, type=MANUAL_KINDS[entry.kind or ""], title="", authors=(), container="",
                  volume=None, issue=None, page=None, article_number=None, year=int(entry.year or 0), month=None,
                  doi=entry.doi, manual=entry.manual)


def _initials(given: str) -> str:
    """'Kaiming' -> 'K.', 'Liang-Chieh' -> 'L.-C.', 'Sultan Daud' -> 'S. D.'."""
    out = []
    for word in given.replace(".", " ").split():
        out.append("-".join(f"{p[0]}." for p in word.split("-") if p))
    return " ".join(out)


def format_authors(authors: tuple[tuple[str, str], ...], max_before_et_al: int) -> str:
    names = [f"{_initials(g)} {f}".strip() for g, f in authors]
    if not names:
        return ""
    if len(names) > max_before_et_al:
        return f"{names[0]} et al."
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _pages(rec: Record) -> str | None:
    if rec.page and re.fullmatch(r"\d+\s*-\s*\d+", rec.page):
        a, b = (p.strip() for p in rec.page.split("-"))
        return f"pp. {a}–{b}"
    number = rec.article_number or rec.page
    return f"art. no. {number}" if number else None


def format_ieee(rec: Record, max_before_et_al: int) -> str:
    """Satu entri daftar pustaka gaya IEEE (Markdown: nama wadah dimiringkan)."""
    if rec.manual:
        return rec.manual
    date = f"{MONTHS[rec.month - 1]} {rec.year}" if rec.month else str(rec.year)
    head = f"{format_authors(rec.authors, max_before_et_al)}, “{rec.title},”"
    pages = _pages(rec)
    if rec.type == JOURNAL_TYPE:
        bits = [f"_{rec.container}_"]
        bits += [f"vol. {rec.volume}"] if rec.volume else []
        bits += [f"no. {rec.issue}"] if rec.issue else []
        bits += [pages] if pages else []
        bits.append(date)
    elif rec.type == CONFERENCE_TYPE:
        bits = [f"in _Proc. {rec.container}_" if not rec.container.lower().startswith("proc") else f"in _{rec.container}_",
                str(rec.year)]
        bits += [pages] if pages else []
    else:
        bits = [f"_{rec.container}_"] if rec.container else []
        bits.append(str(rec.year))
        bits += [pages] if pages else []
    return f"{head} " + ", ".join(bits) + f", doi: {rec.doi}."


@dataclass
class RuleCheck:
    total: int
    journal: int
    recent_journal: int
    self_citations: int
    lines: list[tuple[str, str, bool]] = field(default_factory=list)  # (aturan, nilai, lulus)

    @property
    def passed(self) -> bool:
        return all(ok for _, _, ok in self.lines)


def is_self_citation(rec: Record, self_authors: tuple[str, ...]) -> bool:
    families = {f.lower() for _, f in rec.authors}
    return any(name.lower() in families for name in self_authors)


def check_rules(records: list[Record], cfg: PaperConfig) -> RuleCheck:
    total = len(records)
    journal = sum(r.type == JOURNAL_TYPE for r in records)
    recent = sum(r.type == JOURNAL_TYPE and cfg.recent_from <= r.year <= cfg.recent_to for r in records)
    self_cites = sum(is_self_citation(r, cfg.self_authors) for r in records)
    share = (lambda n: n / total) if total else (lambda n: 0.0)  # noqa: E731
    rc = RuleCheck(total, journal, recent, self_cites)
    rc.lines = [
        (f"Jumlah entri ≥ {cfg.min_count}", str(total), total >= cfg.min_count),
        (f"Artikel jurnal ≥ {cfg.min_journal_share:.0%}", f"{journal}/{total} = {share(journal):.0%}",
         share(journal) >= cfg.min_journal_share),
        (f"Jurnal {cfg.recent_from}–{cfg.recent_to} ≥ {cfg.min_recent_journal_share:.0%} (dari semua entri)",
         f"{recent}/{total} = {share(recent):.0%}", share(recent) >= cfg.min_recent_journal_share),
        (f"Sitasi diri ≤ {cfg.max_self_citation_share:.0%}",
         f"{self_cites}/{total} = {share(self_cites):.0%}" + ("" if cfg.self_authors else " (daftar nama penulis kosong)"),
         share(self_cites) <= cfg.max_self_citation_share),
    ]
    return rc


def title_matches(expected: str, actual: str) -> bool:
    """Bandingkan judul tanpa peduli huruf besar, tanda baca, dan spasi."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", html.unescape(s).lower())  # noqa: E731
    return norm(expected) == norm(actual)
