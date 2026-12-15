"""Verifikasi daftar rujukan lewat Crossref (PRD §14, F7).

    python scripts/verify_references.py               # ambil metadata, tulis CEK_REFERENSI.md + references_verified.json
    python scripts/verify_references.py --abstract k1 k2   # tampilkan abstrak Crossref (dari cache) untuk mengecek klaim

Keluar dengan kode 1 bila ada DOI gagal, judul tidak cocok, atau aturan §14 belum terpenuhi.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floodnet_seg.paper.references import (  # noqa: E402
    PaperConfig,
    Record,
    check_rules,
    fetch_crossref,
    format_ieee,
    load_entries,
    load_paper_config,
    record_from_crossref,
    record_from_manual,
    title_matches,
)

PAUSE_S = 0.2  # jeda sopan antar permintaan ke Crossref (bukan angka eksperimen)
OPENALEX_CACHE = "openalex_abstracts.json"  # abstrak dari OpenAlex untuk DOI yang tidak punya abstrak di Crossref


def _load_cache(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def show_abstracts(cfg: PaperConfig, keys: list[str]) -> int:
    entries = {e.key: e for e in load_entries(cfg.list_path)}
    cache = _load_cache(cfg.cache_path)
    openalex = _load_cache(cfg.cache_path.parent / OPENALEX_CACHE)  # abstrak cadangan (lihat --openalex)
    for key in keys:
        e = entries[key]
        msg = cache.get(e.doi or "", {})
        raw = msg.get("abstract") or openalex.get(e.doi or "") or "(tidak ada abstrak di Crossref/OpenAlex)"
        text = re.sub(r"<[^>]+>", " ", raw)
        print(f"### {key} | {e.doi}\nKlaim: {e.claim}\n{' '.join(text.split())}\n")
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--abstract", nargs="+", metavar="KUNCI", help="Tampilkan abstrak dari cache.")
    args = parser.parse_args()
    cfg = load_paper_config(ROOT / "configs", ROOT)
    if args.abstract:
        return show_abstracts(cfg, args.abstract)

    entries = load_entries(cfg.list_path)
    cache = _load_cache(cfg.cache_path)
    records: list[Record] = []
    problems: list[str] = []
    for e in entries:
        if e.manual:
            records.append(record_from_manual(e))
            continue
        assert e.doi is not None
        try:
            fresh = e.doi not in cache
            msg = fetch_crossref(e.doi, cfg, cache)
            if fresh:
                time.sleep(PAUSE_S)
        except Exception as exc:  # jaringan / DOI tidak ada
            problems.append(f"{e.key}: DOI {e.doi} gagal diambil ({exc})")
            continue
        rec = record_from_crossref(e.key, msg)
        if e.title and not title_matches(e.title, rec.title):
            problems.append(f"{e.key}: judul tidak cocok — harapan “{e.title}”, Crossref “{rec.title}”")
        records.append(rec)
    _save_cache(cfg.cache_path, cache)

    rules = check_rules(records, cfg)
    by_key = {e.key: e for e in entries}
    lines = ["# Cek Referensi (dibangun otomatis oleh `scripts/verify_references.py`, jangan diedit manual)", "",
             "## Aturan template AICT (PRD §14)", "", "| Aturan | Nilai | Lulus |", "|---|---|---|"]
    lines += [f"| {a} | {v} | {'ya' if ok else '**tidak**'} |" for a, v, ok in rules.lines]
    lines += ["", "## Masalah", ""] + ([f"- {p}" for p in problems] or ["- Tidak ada."])
    lines += ["", "## Daftar rujukan", "",
              "| # | Kunci | Jenis | Tahun | Bagian | Klaim yang dirujuk | Cara cek |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(records, 1):
        e = by_key[r.key]
        lines.append(f"| {i} | {r.key} | {r.type}{' (manual)' if r.manual else ''} | {r.year} | {e.section} | "
                     f"{e.claim} | {e.checked} |")
    lines += ["", "## Format IEEE (urutan daftar, bukan urutan sitasi)", ""]
    lines += [f"[{i}] {format_ieee(r, cfg.max_authors_before_et_al)}" + "  " for i, r in enumerate(records, 1)]
    cfg.check_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg.verified_path.write_text(json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")

    for a, v, ok in rules.lines:
        print(f"{'OK ' if ok else 'BELUM'} {a}: {v}")
    for p in problems:
        print("MASALAH", p)
    print(f"Ditulis: {cfg.check_report_path.relative_to(ROOT)}, {cfg.verified_path.relative_to(ROOT)}")
    return 0 if rules.passed and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
