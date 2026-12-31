"""Cek aturan template AICT pada naskah (F8). Ambang dibaca dari ``configs/paper.yaml``."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from floodnet_seg.paper.manuscript import Manuscript
from floodnet_seg.paper.references import Record, check_rules

PLACEHOLDER_MARKS = ("TODO", "XX.X", "[ Figure", "Lastname", "Paper Title:", "Write the abstract", "Theme / Sub-topic",
                     "DD Month", "[X]", "[Year]", "XXXX-XXXX", "10.xxxxx", "@university.edu", "@universitas.ac.id")


@dataclass
class Check:
    rule: str
    value: str
    ok: bool
    blocking: bool = True      # False = peringatan (isian penulis, mis. nama & afiliasi)


@dataclass
class CheckReport:
    items: list[Check] = field(default_factory=list)

    def add(self, rule: str, value: Any, ok: bool, blocking: bool = True) -> None:
        self.items.append(Check(rule, str(value), bool(ok), blocking))

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.items if c.blocking)

    def markdown(self, title: str) -> str:
        lines = [f"### {title}", "", "| Aturan | Nilai | Status |", "|---|---|---|"]
        for c in self.items:
            status = "lulus" if c.ok else ("**GAGAL**" if c.blocking else "peringatan (isian penulis)")
            lines.append(f"| {c.rule} | {c.value} | {status} |")
        return "\n".join(lines)


def words(text: str) -> int:
    return len(re.findall(r"[\w’'-]+", text))


def png_dpi(path: Path) -> float | None:
    """DPI dari chunk pHYs PNG (None bila tidak ada)."""
    data = path.read_bytes()
    i = data.find(b"pHYs")
    if i < 0:
        return None
    x, _, unit = struct.unpack(">IIB", data[i + 4:i + 13])
    return x * 0.0254 if unit == 1 else None


def check_manuscript(ms: Manuscript, rules: dict[str, Any], refs: list[Record], ref_cfg: Any,
                     figure_files: dict[str, Path], full_text: str) -> CheckReport:
    r = CheckReport()
    meta, blocks = ms.meta, ms.blocks
    title = str(meta.get("title", ""))
    r.add(f"Judul ≤ {rules['title_max_words']} kata", words(title), 0 < words(title) <= rules["title_max_words"])
    n_abs = words(str(meta.get("abstract", "")))
    r.add(f"Abstrak {rules['abstract_min_words']}–{rules['abstract_max_words']} kata, satu paragraf", n_abs,
          rules["abstract_min_words"] <= n_abs <= rules["abstract_max_words"] and "\n" not in str(meta.get("abstract", "")).strip())
    kws = [str(k) for k in meta.get("keywords", [])]
    r.add(f"Kata kunci {rules['keywords_min']}–{rules['keywords_max']}", len(kws),
          rules["keywords_min"] <= len(kws) <= rules["keywords_max"])
    r.add("Kata kunci urut abjad", ", ".join(kws), kws == sorted(kws, key=str.lower))
    hay = (title + " " + str(meta.get("abstract", ""))).lower()
    in_ta = sum(k.lower() in hay for k in kws)
    r.add("≥ 2 kata kunci muncul di judul/abstrak", in_ta, in_ta >= 2)

    def section_blocks(prefix: str) -> list:
        return [b for b in blocks if b.section.startswith(prefix) and b.kind != "heading"]

    intro = section_blocks("1.")
    intro_paras = sum(b.kind == "para" for b in intro)
    r.add(f"Pendahuluan {rules['intro_min_paragraphs']}–{rules['intro_max_paragraphs']} paragraf, tanpa subbagian",
          intro_paras, rules["intro_min_paragraphs"] <= intro_paras <= rules["intro_max_paragraphs"]
          and not any(b.kind == "heading" and b.level > 1 and b.section.startswith("1.") for b in blocks))
    n_sub = sum(b.kind == "heading" and b.level == 2 and b.section.startswith("2.") for b in blocks)
    r.add(f"Penelitian terkait {rules['related_min_subsections']}–{rules['related_max_subsections']} subbagian", n_sub,
          rules["related_min_subsections"] <= n_sub <= rules["related_max_subsections"])
    concl = [b for b in section_blocks("5.") if b.kind == "para"]
    r.add(f"Kesimpulan {rules['conclusion_min_paragraphs']}–{rules['conclusion_max_paragraphs']} paragraf", len(concl),
          rules["conclusion_min_paragraphs"] <= len(concl) <= rules["conclusion_max_paragraphs"])

    for kind, numbers, name in (("fig", ms.figure_numbers, "Gambar"), ("tab", ms.table_numbers, "Tabel")):
        block_kind = "figure" if kind == "fig" else "table"
        late = []
        for i, b in enumerate(blocks):
            if b.kind == block_kind:
                first = ms.first_mention.get(f"{kind}:{b.label}")
                if first is None or first >= i:
                    late.append(b.label)
        r.add(f"{name} disebut di teks sebelum muncul", f"{len(numbers)} {name.lower()}; terlambat/tidak disebut: "
              f"{', '.join(late) or '-'}", not late)
    unref = [lab for lab in ms.equation_numbers if f"eq:{lab}" not in ms.first_mention]
    r.add("Semua persamaan bernomor dirujuk di teks", f"{len(ms.equation_numbers)} persamaan; tidak dirujuk: "
          f"{', '.join(unref) or '-'}", not unref)

    low_dpi = [k for k, p in figure_files.items() if (png_dpi(p) or 0) < rules["figure_dpi"] - 1]
    r.add(f"Gambar ≥ {rules['figure_dpi']} DPI (PNG)", f"{len(figure_files)} gambar; kurang: {', '.join(low_dpi) or '-'}",
          not low_dpi)

    rules_refs = check_rules(refs, ref_cfg)
    for rule, value, ok in rules_refs.lines:
        r.add(f"Referensi yang disitasi: {rule}", value, ok, blocking=not rule.startswith("Sitasi diri") or ok)
    r.add("Urutan daftar pustaka = urutan sitasi pertama", f"{len(ms.citation_order)} rujukan", True)

    left = sorted({m for m in PLACEHOLDER_MARKS if re.search(rf"(?<!\w){re.escape(m)}(?!\w)", full_text)})
    author_fields = " ".join([*(str(meta.get(k, "")) for k in ("authors", "contact", "dateline")),
                              *map(str, meta.get("affiliations", []))])
    r.add("Isian nama/afiliasi/e-mail penulis", "belum diisi" if "[" in author_fields else "terisi",
          "[" not in author_fields, blocking=False)
    marked = re.search(r"\^[^^]*\*[^^]*\^", str(meta.get("authors", ""))) and "*" in str(meta.get("contact", ""))
    r.add("Penulis korespondensi ditandai (*) dan punya e-mail", "ya" if marked else "belum", bool(marked), blocking=False)
    r.add("Kontribusi penulis", "terisi" if meta.get("contributions") else "belum diisi", bool(meta.get("contributions")),
          blocking=False)
    other = meta.get("other_abstract")
    if other is not None:
        n_other = words(str(other))
        r.add(f"Abstrak bahasa kedua {rules['abstract_min_words']}–{rules['abstract_max_words']} kata", n_other,
              rules["abstract_min_words"] <= n_other <= rules["abstract_max_words"])
    r.add("Tidak ada sisa teks contoh template", ", ".join(left) or "-", not left)
    return r
