"""Bangun naskah paper AICT (F8): docx Inggris + draf Indonesia dari teks sumber, angka laporan, dan referensi.

    python scripts/build_paper.py                 # kedua bahasa, versi AICT + hitam-putih; gambar dibuat ulang
    python scripts/build_paper.py --lang en --reuse-figures

Syarat: `floodnet report` sudah dijalankan pada hasil test lengkap, dan `scripts/verify_references.py` sudah
menulis `docs/paper/references_verified.json`. Keluaran: `results/paper/` (docx, gambar) dan
`docs/paper/CEK_NASKAH.md`. Kode keluar 1 bila ada aturan template yang gagal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floodnet_seg.config import load_config  # noqa: E402
from floodnet_seg.paper.checks import check_manuscript  # noqa: E402
from floodnet_seg.paper.docx_writer import DocxBuilder, docx_text  # noqa: E402
from floodnet_seg.paper.facts import add_analysis_facts, load_facts  # noqa: E402
from floodnet_seg.paper.figures import build_paper_figures, existing_figures, with_dpi  # noqa: E402
from floodnet_seg.paper.manuscript import (  # noqa: E402
    Manuscript,
    ManuscriptError,
    inline_runs,
    italicise,
    load_manuscript,
    term_pattern,
)
from floodnet_seg.paper.references import Record, format_ieee, load_paper_config  # noqa: E402
from floodnet_seg.paper.tables import build_prior_table, build_tables  # noqa: E402
from floodnet_seg.reporting.analysis import analyze_test  # noqa: E402
from floodnet_seg.reporting.results import collect_results  # noqa: E402

LABELS = {
    "en": {"abstract": "Abstract: ", "keywords": "Index Terms: ", "fig": "Fig.", "tab": "Table",
           "contributions": "AUTHOR CONTRIBUTIONS"},
    "id": {"abstract": "Abstrak: ", "keywords": "Kata Kunci: ", "fig": "Gambar", "tab": "Tabel",
           "contributions": "KONTRIBUSI PENULIS"},
}
HEADING_STYLE = {1: "Heading1-AICT", 2: "Heading2-AICT", 3: "Heading3-AICT"}


def load_records(path: Path) -> dict[str, Record]:
    out = {}
    for d in json.loads(path.read_text(encoding="utf-8")):
        d["authors"] = tuple(tuple(a) for a in d["authors"])
        out[d["key"]] = Record(**d)
    return out


AUTHOR_KEYS = ("authors", "affiliations", "contact", "dateline", "contributions")
CONFLICT_HEADINGS = ("CONFLICTS OF INTEREST", "KONFLIK KEPENTINGAN")  # kontribusi penulis disisipkan sebelum bagian ini


def load_local_authors(path: Path) -> dict:
    """Isian penulis asli dari berkas lokal (tidak di-commit); kosong bila berkas tidak ada."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {k: data[k] for k in AUTHOR_KEYS if k in data}


def write_docx(ms: Manuscript, tables: dict, figures: dict[str, Path], records: dict[str, Record], rules: dict,
               max_authors: int, out: Path, bw: dict | None = None) -> Path:
    lab = LABELS[ms.lang]
    d = DocxBuilder(ROOT / rules["template"], rules["header_fill"], rules["best_row_fill"], rules["best_row_color"], bw)
    terms = term_pattern(rules["italic_terms_id"], rules["proper_names_id"])
    own = terms if ms.lang == "id" else None          # istilah asing dimiringkan di naskah Indonesia
    d.italic = own
    d.keep_rows = rules["table_keep_together_max_rows"]
    meta = ms.meta
    d.paragraph("Title-AICT", meta["title"])
    d.authors(str(meta.get("authors", "")))
    for aff in meta.get("affiliations", []):
        d.paragraph("Affiliation-AICT", str(aff))
    if meta.get("contact"):
        d.paragraph("Affiliation-AICT", str(meta["contact"]))
    if meta.get("dateline"):
        d.paragraph("DateLine-AICT", str(meta["dateline"]))
    d.paragraph("Normal-AICT", "")
    d.labelled("Abstract-AICT", lab["abstract"], italicise(inline_runs(meta["abstract"]), own))
    d.labelled("IndexTerms-AICT", lab["keywords"], [(", ".join(meta["keywords"]) + ".", False, False)])
    if meta.get("other_abstract"):       # abstrak dwibahasa (panduan penulisan): bahasa kedua sesudah bahasa naskah
        other = "id" if ms.lang == "en" else "en"
        runs = inline_runs(meta["other_abstract"])
        runs = italicise(runs, terms) if other == "id" else [(t, b, True) for t, b, _ in runs]
        d.paragraph("Normal-AICT", "")
        d.labelled("Abstract-AICT", LABELS[other]["abstract"], runs)
        d.labelled("IndexTerms-AICT", LABELS[other]["keywords"],
                   [(", ".join(meta["other_keywords"]) + ".", False, other == "en")])
    number_counter = 0
    for b in ms.blocks:
        b_runs = italicise(b.runs, own)
        if b.kind == "heading":
            if b.text in CONFLICT_HEADINGS and meta.get("contributions"):
                d.paragraph("Normal-AICT", "")
                d.paragraph(HEADING_STYLE[1], lab["contributions"])
                d.paragraph("Acknowledgment-AICT", str(meta["contributions"][ms.lang]))
            if b.level == 1:
                d.paragraph("Normal-AICT", "")
            d.paragraph(HEADING_STYLE[b.level], b.text)
            number_counter = 0
        elif b.kind == "para":
            d.paragraph("Acknowledgment-AICT" if b.back else "BodyText-AICT", b_runs)
            number_counter = 0
        elif b.kind == "bullet":
            d.paragraph("ListBullet-AICT", [("• ", False, False), *b_runs])
        elif b.kind == "number":
            number_counter += 1
            d.paragraph("ListNumber-AICT", [(f"{number_counter}. ", False, False), *b_runs])
        elif b.kind == "equation":
            d.equation(b.text)
            d.paragraph("EquationNumber-AICT", f"({b.number})")
        elif b.kind == "figure":
            width = rules["figure_width_mm"] if b.width == "full" else rules["figure_half_width_mm"]
            d.figure(figures[b.source], width, rules["figure_max_height_mm"])
            d.caption("FigureCaption-AICT", f"{lab['fig']} {b.number}. ", b_runs)
        elif b.kind == "table":
            d.caption("TableCaption-AICT", f"{lab['tab']} {b.number}. ", b_runs)
            d.table(tables[b.source])
        elif b.kind == "note":
            d.paragraph("FigureCaption-AICT", b_runs)
        elif b.kind == "references":
            for i, key in enumerate(ms.citation_order, 1):
                d.reference(i, format_ieee(records[key], max_authors))
    return d.save(out, meta["title"], str(meta.get("running_title", "")))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", nargs="+", choices=["en", "id"], default=["en", "id"])
    parser.add_argument("--reuse-figures", action="store_true", help="Pakai gambar di results/paper/figures bila ada.")
    args = parser.parse_args()

    cfg = load_config()
    ref_cfg = load_paper_config(ROOT / "configs", ROOT)
    rules = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_text(encoding="utf-8"))["manuscript"]
    out_dir = ROOT / rules["output_dir"]
    exploratory = yaml.safe_load((ROOT / "configs" / "exploratory.yaml").read_text(encoding="utf-8"))
    facts = load_facts(cfg, ROOT / rules["report_dir"], ROOT / exploratory["output"])
    records = load_records(ref_cfg.verified_path)
    local_authors = load_local_authors(ROOT / rules["authors_local"])

    fig_dir = out_dir / "figures"
    pcfg = with_dpi(cfg, rules["figure_render_dpi"])
    results = collect_results(pcfg)
    ta = analyze_test(pcfg, results)
    add_analysis_facts(facts, ta, results)
    prior = yaml.safe_load((ROOT / rules["prior_work"]).read_text(encoding="utf-8"))
    figures = existing_figures(fig_dir) if args.reuse_figures else {}
    if not figures.get("G1"):
        print("Membuat gambar paper (bahasa Inggris)...")
        figures = build_paper_figures(pcfg, fig_dir, rules["figure_render_dpi"], results, ta)

    report_md = ["# Cek Naskah (dibangun otomatis oleh `scripts/build_paper.py`, jangan diedit manual)", ""]
    all_ok = True
    for lang in args.lang:
        try:
            ms = load_manuscript(ROOT / rules["sources"][lang], facts, set(records), lang)
        except ManuscriptError as exc:
            print(f"[{lang}] GAGAL: {exc}")
            return 1
        ms.meta.update(local_authors)
        other = load_manuscript(ROOT / rules["sources"]["id" if lang == "en" else "en"], facts, set(records),
                                "id" if lang == "en" else "en")
        ms.meta["other_abstract"], ms.meta["other_keywords"] = other.meta["abstract"], other.meta["keywords"]

        def cite(key: str, ms: Manuscript = ms) -> str:
            if key not in ms.citation_order:
                raise ManuscriptError(f"Tabel menyitasi {key} yang belum disitasi di teks sebelumnya")
            return f"[{ms.citation_order.index(key) + 1}]"

        tables = build_tables(cfg, facts, lang, cite, rules["system_ram_gb"])
        tables["prior"] = build_prior_table(prior, records, lang, cite)
        used = {b.source for b in ms.blocks if b.kind == "figure"}
        out = write_docx(ms, tables, figures, records, rules, ref_cfg.max_authors_before_et_al,
                         out_dir / f"paper_{lang}.docx")
        bw = rules["bw_variant"]
        out_bw = write_docx(ms, tables, figures, records, rules, ref_cfg.max_authors_before_et_al,
                            out_dir / f"paper_{lang}{bw['suffix']}.docx", bw)
        cited = [records[k] for k in ms.citation_order]
        rep = check_manuscript(ms, rules, cited, ref_cfg, {k: figures[k] for k in used}, docx_text(out))
        all_ok &= rep.passed
        report_md += [rep.markdown(f"{'Inggris' if lang == 'en' else 'Indonesia'} — `{out.relative_to(ROOT)}`"), ""]
        report_md += [f"Salinan tabel hitam-putih (isi sama): `{out_bw.relative_to(ROOT)}`", ""]
        print(f"[{lang}] {out.relative_to(ROOT)} (+ {out_bw.name}): {len(ms.citation_order)} rujukan, {len(ms.figure_numbers)} gambar, "
              f"{len(ms.table_numbers)} tabel, {len(ms.equation_numbers)} persamaan")
        for c in rep.items:
            if not c.ok:
                print(f"   {'GAGAL' if c.blocking else 'peringatan'}: {c.rule} -> {c.value}")
    (ROOT / rules["check_report"]).write_text("\n".join(report_md) + "\n", encoding="utf-8")
    print("Semua aturan template lulus." if all_ok else "Ada aturan yang GAGAL (lihat di atas).")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
