"""Pengurai teks sumber naskah (F8) -> blok dokumen dengan angka, sitasi, dan nomor yang sudah diselesaikan.

Sintaks sumber (``docs/paper/naskah_*.md``):

- Front matter YAML di antara ``---``: ``title``, ``authors``, ``affiliations``, ``contact``, ``dateline``,
  ``abstract``, ``keywords``.
- ``# 1. INTRODUCTION`` / ``## 2.1 Judul`` / ``### Judul``: judul bagian. ``#! ACKNOWLEDGMENT``: bagian penutup
  tanpa nomor (paragrafnya bergaya Acknowledgment). ``#! REFERENCES``: tempat daftar pustaka (otomatis).
- Paragraf dipisah baris kosong. ``- teks``: butir; ``1. teks``: daftar bernomor.
- ``@eq LABEL: rumus``: persamaan bernomor. ``@fig LABEL SUMBER [full|half]: keterangan``: gambar.
  ``@table LABEL: keterangan``: tabel (isi dibangun kode dari laporan). ``@note teks`` di bawah tabel.
- Dalam teks: ``{{KUNCI|format}}`` angka (lihat ``facts.py``); ``[@a; @b]`` sitasi IEEE; ``{eq:L}`` -> "(1)";
  ``{fig:L}`` / ``{tab:L}`` -> nomor; ``*miring*``; ``**tebal**``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from floodnet_seg.paper.facts import Facts, fmt

Run = tuple[str, bool, bool]  # (teks, tebal, miring)

PLACEHOLDER = re.compile(r"\{\{([^{}|]+)\|([^{}]+)\}\}")
CITATION = re.compile(r"\[@([^\]]+)\]")
CROSSREF = re.compile(r"\{(eq|fig|tab):([\w-]+)\}")
INLINE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*")


class ManuscriptError(ValueError):
    """Teks sumber naskah tidak valid."""


@dataclass
class Block:
    kind: str                      # heading, para, bullet, number, equation, figure, table, note, references
    text: str = ""
    level: int = 0
    label: str = ""
    source: str = ""               # gambar: kunci sumber (G1, G3, ...); tabel: = label
    width: str = "full"
    section: str = ""              # judul bagian tingkat 1 tempat blok ini berada
    back: bool = False             # bagian penutup (Acknowledgment, ...)
    runs: list[Run] = field(default_factory=list)
    number: int = 0


@dataclass
class Manuscript:
    meta: dict[str, Any]
    blocks: list[Block]
    citation_order: list[str] = field(default_factory=list)
    figure_numbers: dict[str, int] = field(default_factory=dict)
    table_numbers: dict[str, int] = field(default_factory=dict)
    equation_numbers: dict[str, int] = field(default_factory=dict)
    first_mention: dict[str, int] = field(default_factory=dict)   # "fig:L" -> indeks blok penyebutan pertama
    lang: str = "en"


def parse(text: str) -> tuple[dict[str, Any], list[Block]]:
    if not text.startswith("---"):
        raise ManuscriptError("Naskah harus diawali front matter YAML (---)")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    blocks: list[Block] = []
    section, back = "", False
    for chunk in re.split(r"\n\s*\n", body.strip()):
        lines = [ln.rstrip() for ln in chunk.strip().splitlines() if not ln.strip().startswith("<!--")]
        if not lines:
            continue
        for line_block in _split_lines(lines):
            first = line_block[0]
            joined = " ".join(s.strip() for s in line_block)
            if first.startswith("#"):
                m = re.match(r"(#+)(!?)\s+(.*)", first)
                if not m:
                    raise ManuscriptError(f"Judul tidak dikenali: {first}")
                level, back_mark, title = len(m.group(1)), m.group(2) == "!", m.group(3).strip()
                if level == 1:
                    section, back = title, back_mark
                if back_mark and title.upper().startswith(("REFERENCES", "DAFTAR PUSTAKA")):
                    blocks.append(Block("heading", title, 1, section=section, back=True))
                    blocks.append(Block("references", section=section, back=True))
                    continue
                blocks.append(Block("heading", title, level, section=section, back=back))
            elif first.startswith("@eq "):
                label, formula = _directive(joined[4:])
                blocks.append(Block("equation", formula, label=label, section=section))
            elif first.startswith("@fig "):
                head, caption = _directive(joined[5:])
                parts = head.split()
                if len(parts) not in (2, 3):
                    raise ManuscriptError(f"@fig butuh 'LABEL SUMBER [full|half]': {first}")
                width = parts[2] if len(parts) == 3 else "full"
                blocks.append(Block("figure", caption, label=parts[0], source=parts[1], width=width, section=section))
            elif first.startswith("@table "):
                label, caption = _directive(joined[7:])
                blocks.append(Block("table", caption, label=label, source=label, section=section))
            elif first.startswith("@note "):
                blocks.append(Block("note", joined[6:].strip(), section=section))
            elif first.startswith("- "):
                blocks.append(Block("bullet", joined[2:].strip(), section=section, back=back))
            elif re.match(r"\d+\.\s", first):
                blocks.append(Block("number", re.sub(r"^\d+\.\s+", "", joined), section=section, back=back))
            else:
                blocks.append(Block("para", joined, section=section, back=back))
    return meta, blocks


def _split_lines(lines: list[str]) -> list[list[str]]:
    """Pisah potongan menjadi blok: tiap butir/direktif/judul memulai blok baru; baris lanjutan ikut blok sebelumnya."""
    out: list[list[str]] = []
    for ln in lines:
        s = ln.strip()
        starts = s.startswith(("#", "@eq ", "@fig ", "@table ", "@note ", "- ")) or re.match(r"\d+\.\s", s)
        if starts or not out:
            out.append([s])
        else:
            out[-1].append(s)
    return out


def _directive(text: str) -> tuple[str, str]:
    if ":" not in text:
        raise ManuscriptError(f"Direktif butuh ':' : {text}")
    head, rest = text.split(":", 1)
    return head.strip(), rest.strip()


def _compress(numbers: list[int]) -> str:
    """[1,2,3,5] -> "1–3,5"; dua angka berurutan ditulis "1,2" (aturan template)."""
    nums = sorted(set(numbers))
    groups: list[list[int]] = []
    for n in nums:
        if groups and n == groups[-1][-1] + 1:
            groups[-1].append(n)
        else:
            groups.append([n])
    parts = []
    for g in groups:
        parts.append(f"{g[0]}–{g[-1]}" if len(g) >= 3 else ",".join(str(x) for x in g))
    return ",".join(parts)


def resolve(meta: dict[str, Any], blocks: list[Block], facts: Facts, known_refs: set[str], lang: str) -> Manuscript:
    ms = Manuscript(meta, blocks, lang=lang)
    for kind, attr in (("figure", ms.figure_numbers), ("table", ms.table_numbers), ("equation", ms.equation_numbers)):
        for b in blocks:
            if b.kind == kind:
                if b.label in attr:
                    raise ManuscriptError(f"Label ganda: {kind} {b.label}")
                attr[b.label] = b.number = len(attr) + 1

    def fill(text: str, index: int) -> str:
        def ph(m: re.Match[str]) -> str:
            return fmt(facts.raw(m.group(1).strip()), m.group(2).strip(), lang)

        def cite(m: re.Match[str]) -> str:
            keys = [k.strip().lstrip("@") for k in re.split(r"[;,]", m.group(1)) if k.strip()]
            for k in keys:
                if k not in known_refs:
                    raise ManuscriptError(f"Sitasi ke kunci yang tidak ada di referensi.yaml: {k}")
                if k not in ms.citation_order:
                    ms.citation_order.append(k)
            return "[" + _compress([ms.citation_order.index(k) + 1 for k in keys]) + "]"

        def xref(m: re.Match[str]) -> str:
            kind, label = m.group(1), m.group(2)
            table = {"eq": ms.equation_numbers, "fig": ms.figure_numbers, "tab": ms.table_numbers}[kind]
            if label not in table:
                raise ManuscriptError(f"Rujukan silang ke label tak dikenal: {kind}:{label}")
            ms.first_mention.setdefault(f"{kind}:{label}", index)
            return f"({table[label]})" if kind == "eq" else str(table[label])

        text = PLACEHOLDER.sub(ph, text)
        text = CITATION.sub(cite, text)
        return CROSSREF.sub(xref, text)

    for key in ("abstract", "title"):
        if key in meta:
            meta[key] = " ".join(fill(str(meta[key]), -1).split())
    for i, b in enumerate(blocks):
        if b.text:
            b.text = fill(b.text, i)
            b.runs = inline_runs(b.text)
    leftovers = [b.text for b in blocks if re.search(r"\{\{|\{(eq|fig|tab):|\[@", b.text)]
    if leftovers:
        raise ManuscriptError(f"Placeholder tersisa: {leftovers[0][:80]}")
    return ms


def inline_runs(text: str) -> list[Run]:
    runs: list[Run] = []
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], False, False))
        runs.append((m.group(1), True, False) if m.group(1) is not None else (m.group(2), False, True))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False, False))
    return runs


def italicise(runs: list[Run], pattern: re.Pattern[str] | None) -> list[Run]:
    """Miringkan istilah asing (naskah Indonesia) tanpa mengubah teks maupun tebal/miring yang sudah ada."""
    if pattern is None:
        return runs
    out: list[Run] = []
    for text, bold, italic in runs:
        if italic:
            out.append((text, bold, italic))
            continue
        pos = 0
        for m in pattern.finditer(text):
            if m.start() > pos:
                out.append((text[pos:m.start()], bold, False))
            out.append((m.group(0), bold, True))
            pos = m.end()
        if pos < len(text):
            out.append((text[pos:], bold, False))
    return out


def term_pattern(terms: list[str], keep: list[str] | None = None) -> re.Pattern[str] | None:
    """Pola kata utuh; istilah terpanjang didahulukan. "nnU-Net", nama berkas, dan URL tidak ikut.

    ``keep``: nama diri yang memuat istilah (mis. "Swin Transformer") sehingga tidak dimiringkan; peka huruf besar.
    """
    if not terms:
        return None
    body = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    guards = "".join(rf"(?<!{re.escape(k[:k.lower().index(t.lower())])})" if k.lower().index(t.lower())
                     else rf"(?!{re.escape(k)})"
                     for k in keep or [] for t in [next(t for t in terms if t.lower() in k.lower())])
    return re.compile(rf"(?<![\w/.@])(?:(?<=antar-)|(?<!-)){guards}(?i:{body})(?![\w/])")


def load_manuscript(path: Path, facts: Facts, known_refs: set[str], lang: str) -> Manuscript:
    meta, blocks = parse(path.read_text(encoding="utf-8"))
    return resolve(meta, blocks, facts, known_refs, lang)
