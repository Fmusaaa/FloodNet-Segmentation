"""Uji modul naskah (F8): format angka, pengurai naskah, sitasi, penulis docx, dan cek aturan. Tanpa data asli."""

from __future__ import annotations

import struct
import zipfile
import zlib
from pathlib import Path

import pytest

from floodnet_seg.paper.checks import check_manuscript, png_dpi, words
from floodnet_seg.paper.docx_writer import DocxBuilder, TableSpec, docx_text, top_level_children
from floodnet_seg.paper.facts import FactError, Facts, fmt
from floodnet_seg.paper.manuscript import ManuscriptError, _compress, inline_runs, parse, resolve
from floodnet_seg.paper.references import load_paper_config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "paper" / "AICT_Paper_Template.docx"

SOURCE = """---
title: "A Short Title"
keywords: [alpha, beta]
abstract: "Score {{A.x|pct1}}% [@k2]."
---

# 1. INTRODUCTION

First [@k1; @k2; @k3] see Fig. {fig:f1} and {eq:e1}.

- bullet *italic* and **bold**

@eq e1: y = a_{i} x^{2}

@fig f1 G1 half: Caption {{A.x|f2}}.

# 2. RELATED WORK

## 2.1 One

Again [@k1].

#! REFERENCES
"""


def test_fmt_languages_and_specs() -> None:
    assert fmt(0.70314, "pct2", "en") == "70.31"
    assert fmt(0.70314, "pct2", "id") == "70,31"
    assert fmt(0.0463, "spct2", "en") == "+4.63"
    assert fmt(1445, "int", "en") == "1,445" and fmt(1445, "int", "id") == "1.445"
    assert fmt(1.0957, "x2", "en") == "1.10×"
    assert fmt(2.8e-27, "p", "en") == "< 0.001" and fmt(2.8e-27, "p", "id") == "< 0,001"
    assert fmt(0.0123, "p", "en") == "= 0.012"
    assert fmt([42, 43, 44], "list", "en") == "42, 43, 44"
    with pytest.raises(FactError):
        fmt(1.0, "bogus", "en")


def test_facts_unknown_key() -> None:
    with pytest.raises(FactError):
        Facts({"A.x": 1}).raw("A.y")


def test_citation_compression() -> None:
    assert _compress([1, 2, 3, 5]) == "1–3,5"
    assert _compress([2, 1]) == "1,2"
    assert _compress([4, 1, 2, 6, 5]) == "1,2,4–6"


def test_parse_and_resolve_numbers_citations_in_order() -> None:
    meta, blocks = parse(SOURCE)
    ms = resolve(meta, blocks, Facts({"A.x": 0.5}), {"k1", "k2", "k3"}, "en")
    # abstrak di-resolve lebih dulu -> k2 menjadi [1]
    assert ms.meta["abstract"] == "Score 50.0% [1]."
    assert ms.citation_order == ["k2", "k1", "k3"]
    para = next(b for b in ms.blocks if b.kind == "para")
    assert para.text == "First [1–3] see Fig. 1 and (1)."
    fig = next(b for b in ms.blocks if b.kind == "figure")
    assert (fig.source, fig.width, fig.number, fig.text) == ("G1", "half", 1, "Caption 0.50.")
    assert ms.first_mention["fig:f1"] < ms.blocks.index(fig)
    bullet = next(b for b in ms.blocks if b.kind == "bullet")
    assert bullet.runs == [("bullet ", False, False), ("italic", False, True), (" and ", False, False), ("bold", True, False)]
    assert [b.kind for b in ms.blocks][-2:] == ["heading", "references"]
    assert next(b for b in ms.blocks if b.text == "2.1 One").section == "2. RELATED WORK"


def test_resolve_rejects_unknown_citation_and_label() -> None:
    meta, blocks = parse(SOURCE)
    with pytest.raises(ManuscriptError):
        resolve(meta, blocks, Facts({"A.x": 0.5}), {"k1", "k2"}, "en")
    bad = SOURCE.replace("{fig:f1}", "{fig:nope}")
    meta, blocks = parse(bad)
    with pytest.raises(ManuscriptError):
        resolve(meta, blocks, Facts({"A.x": 0.5}), {"k1", "k2", "k3"}, "en")


def test_inline_runs_plain() -> None:
    assert inline_runs("plain") == [("plain", False, False)]


def _png(path: Path, dpi: int) -> Path:
    """PNG 2×1 piksel dengan chunk pHYs (DPI)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    ppm = round(dpi / 0.0254)
    raw = zlib.compress(b"\x00" + b"\xff\xff\xff" * 2)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0))
                     + chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1)) + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    return path


def test_png_dpi_and_words(tmp_path: Path) -> None:
    assert round(png_dpi(_png(tmp_path / "a.png", 300)) or 0) == 300
    assert words("U-Net vs DeepLabV3+ on FloodNet") == 5


def test_top_level_children() -> None:
    xml = '<w:p><w:r><w:t>a</w:t></w:r></w:p><w:tbl><w:tr/></w:tbl><w:sectPr><w:pgSz/></w:sectPr>'
    parts = top_level_children(xml)
    assert [p[:6] for p in parts] == ["<w:p><", "<w:tbl", "<w:sec"]


@pytest.mark.skipif(not TEMPLATE.is_file(), reason="template AICT tidak ada")
def test_docx_builder_on_template(tmp_path: Path) -> None:
    d = DocxBuilder(TEMPLATE, "1A3A6B", "E8F0FB", "1A3A6B")
    d.paragraph("Title-AICT", "My Title")
    d.paragraph("BodyText-AICT", [("Body with λ_{CE} & <tags>", False, False)])
    d.equation("y = x^{2}")
    d.figure(_png(tmp_path / "f.png", 300), 75)
    d.table(TableSpec(["A", "B"], [["1", "**2**"], ["3", "4"]], [1, 1], best_rows=(1,)))
    d.reference(1, 'A. B, "T," _Journal Name_, vol. 1, 2024, doi: 10.1/a_b_c.')
    out = d.save(tmp_path / "x.docx", "My Title", "Short")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        doc = z.read("word/document.xml").decode("utf-8")
        rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
        headers = "".join(z.read(n).decode("utf-8") for n in names if n.startswith("word/header"))
    assert "word/media/fig1.png" in names and 'Id="rIdFig1"' in rels
    assert doc.count("<w:sectPr") == 1 and "logo-name" not in doc or "r:embed" in doc
    assert "Replace with Running Title" not in headers and "Short" in headers
    assert 'w:vertAlign w:val="subscript"' in doc and 'w:vertAlign w:val="superscript"' in doc
    assert 'w:fill="E8F0FB"' in doc
    text = docx_text(out)
    assert "My Title" in text and "Body with λCE & <tags>" in text
    assert "LAYOUT GUIDE" not in text and "First Author Name" not in text
    assert "Journal Name" in text and "10.1/a_b_c" in text  # DOI bergaris bawah tidak dimiringkan
    with zipfile.ZipFile(out) as z:
        core = z.read("docProps/core.xml").decode("utf-8")
    assert "python-docx" not in core and "<dc:title>My Title</dc:title>" in core


def test_docx_figure_height_cap(tmp_path: Path) -> None:
    """Gambar tinggi diperkecil proporsional agar muat bersama keterangannya."""
    png = tmp_path / "tall.png"
    _png(png, 300)
    data = bytearray(png.read_bytes())
    data[16:24] = struct.pack(">II", 100, 300)      # lebar 100 px, tinggi 300 px (hanya header yang dibaca)
    png.write_bytes(bytes(data))
    d = DocxBuilder(TEMPLATE, "1A3A6B", "E8F0FB", "1A3A6B")
    d.figure(png, 160, max_height_mm=150)
    doc = "".join(d.parts)
    import re
    cx, cy = (int(v) for v in re.search(r'wp:extent cx="(\d+)" cy="(\d+)"', doc).groups())
    assert abs(cy / 36000 - 150) < 0.1 and abs(cx / 36000 - 50) < 0.1


def test_check_manuscript_flags_problems(tmp_path: Path) -> None:
    meta, blocks = parse(SOURCE)
    ms = resolve(meta, blocks, Facts({"A.x": 0.5}), {"k1", "k2", "k3"}, "en")
    rules = {"title_max_words": 20, "abstract_min_words": 150, "abstract_max_words": 250, "keywords_min": 5,
             "keywords_max": 10, "intro_min_paragraphs": 4, "intro_max_paragraphs": 6, "related_min_subsections": 2,
             "related_max_subsections": 4, "conclusion_min_paragraphs": 2, "conclusion_max_paragraphs": 3,
             "figure_dpi": 300}
    ref_cfg = load_paper_config(ROOT / "configs", ROOT)
    rep = check_manuscript(ms, rules, [], ref_cfg, {"G1": _png(tmp_path / "g.png", 150)}, "text TODO")
    failed = {c.rule for c in rep.items if not c.ok and c.blocking}
    assert not rep.passed
    assert any(r.startswith("Abstrak") for r in failed) and any(r.startswith("Kata kunci 5") for r in failed)
    assert any(r.startswith("Gambar ≥") for r in failed) and "Tidak ada sisa teks contoh template" in failed
    assert any(r.startswith("Referensi yang disitasi: Jumlah") for r in failed)
    assert not any(r.startswith("Gambar disebut") for r in failed)


@pytest.mark.skipif(not TEMPLATE.is_file(), reason="template AICT tidak ada")
def test_docx_builder_black_white_tables(tmp_path: Path) -> None:
    bw = {"color": "000000", "outer_rule_size": 12, "header_rule_size": 6}
    d = DocxBuilder(TEMPLATE, "1A3A6B", "E8F0FB", "1A3A6B", bw)
    d.caption("TableCaption-AICT", "Table 1. ", [("Caption", False, False)])
    d.table(TableSpec(["A", "B"], [["1", "2"], ["3", "4"]], [1, 1], best_rows=(0,)))
    out = d.save(tmp_path / "bw.docx", "T")
    with zipfile.ZipFile(out) as z:
        doc = z.read("word/document.xml").decode("utf-8")
    body = doc[doc.index("Caption"):]
    assert "1A3A6B" not in body and "E8F0FB" not in body and "w:fill=" not in body
    assert body.count('w:sz="12"') == 2 * 2  # garis atas (judul kolom) + garis bawah (baris terakhir), 2 kolom
    assert body.count('w:sz="6"') == 2 and '<w:left w:val="nil"/>' in body
    assert '<w:color w:val="000000"/>' in body


def test_italicise_foreign_terms() -> None:
    from floodnet_seg.paper.manuscript import italicise, term_pattern
    pat = term_pattern(["encoder", "seed", "mask", "transformer", "run"], ["Swin Transformer", "Mask R-CNN"])
    runs = italicise([("Encoder-nya antar-seed pada nnU-Net, Swin Transformer, Mask R-CNN, dan mask transformer", False, False),
                      ("seed", True, False)], pat)
    assert [t for t, _, i in runs if i] == ["Encoder", "seed", "mask", "transformer", "seed"]
    assert "".join(t for t, _, _ in runs).startswith("Encoder-nya antar-seed pada nnU-Net, Swin Transformer, Mask R-CNN")
    assert runs[-1] == ("seed", True, True)
    assert italicise([("encoder", False, False)], None) == [("encoder", False, False)]


@pytest.mark.skipif(not TEMPLATE.is_file(), reason="template AICT tidak ada")
def test_masthead_placeholders_removed_and_small_tables_kept(tmp_path: Path) -> None:
    d = DocxBuilder(TEMPLATE, "1A3A6B", "E8F0FB", "1A3A6B", keep_rows=5)
    d.caption("TableCaption-AICT", "Table 1. ", [("Caption", False, False)])
    assert "<w:keepNext/>" in d.parts.pop()             # judul selalu sehalaman dengan tabel
    d.table(TableSpec(["A"], [["1"], ["2"]], [1]))
    assert d.parts[0].count("<w:keepNext/>") == 2       # judul kolom + baris pertama, bukan baris terakhir
    text = docx_text(d.save(tmp_path / "m.docx", "T"))
    assert "Academic Insight" in text and "Vol. [X]" not in text and "10.xxxxx" not in text


def test_precision_recall_facts() -> None:
    """Presisi/recall/F1 makro dirata-rata per run dulu, baru atas seed; F1 = Dice."""
    from types import SimpleNamespace as NS

    import numpy as np

    from floodnet_seg.paper.facts import _add_precision_recall
    cms = {1: np.array([[8, 2], [0, 10]]), 2: np.array([[10, 0], [5, 5]])}
    facts = Facts({}, NS(classes=NS(names=["a", "b"])))
    results = NS(models=["m"], seeds=[1, 2], run=lambda m, s: NS(test=NS(confusion=cms[s])))
    _add_precision_recall(facts, NS(models={"m": NS(model_id="M1")}), results)
    assert facts.values["P.M1.a.recall"] == pytest.approx((0.8 + 1.0) / 2)
    assert facts.values["P.M1.a.precision"] == pytest.approx((1.0 + 10 / 15) / 2)
    assert facts.values["P.M1.recall_mean"] == pytest.approx(((0.8 + 1.0) / 2 + (1.0 + 0.5) / 2) / 2)
    p, r = 1.0, 0.8
    f1_seed1, f1_seed2 = 2 * p * r / (p + r), 2 * (10 / 15) / (1 + 10 / 15)
    assert facts.values["P.M1.a.f1"] == pytest.approx((f1_seed1 + f1_seed2) / 2)
