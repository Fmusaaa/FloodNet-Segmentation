"""Bangun docs/PENJELASAN.md (F9) dari docs/penjelasan_sumber.md: placeholder {{KUNCI|format}} diisi dari laporan.

    python scripts/build_penjelasan.py

Syarat: `floodnet report` sudah dijalankan pada hasil test lengkap. Format angka bahasa Indonesia (desimal koma).
Kode keluar 1 bila ada placeholder yang tidak dikenal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floodnet_seg.config import load_config  # noqa: E402
from floodnet_seg.paper.facts import FactError, add_analysis_facts, fmt, load_facts  # noqa: E402
from floodnet_seg.paper.manuscript import PLACEHOLDER  # noqa: E402
from floodnet_seg.reporting.analysis import analyze_test  # noqa: E402
from floodnet_seg.reporting.results import collect_results  # noqa: E402

LANG = "id"
HEADER = ("<!-- Dibangun otomatis oleh `python scripts/build_penjelasan.py` dari `docs/penjelasan_sumber.md`. "
          "Jangan diedit langsung. -->\n\n")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    paper = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_text(encoding="utf-8"))
    rules, spec = paper["manuscript"], paper["explainer"]
    cfg = load_config()
    exploratory = yaml.safe_load((ROOT / "configs" / "exploratory.yaml").read_text(encoding="utf-8"))
    facts = load_facts(cfg, ROOT / rules["report_dir"], ROOT / exploratory["output"])
    results = collect_results(cfg)
    add_analysis_facts(facts, analyze_test(cfg, results), results)
    source = (ROOT / spec["source"]).read_text(encoding="utf-8")
    try:
        text = PLACEHOLDER.sub(lambda m: fmt(facts.raw(m.group(1).strip()), m.group(2).strip(), LANG), source)
    except FactError as exc:
        print(f"GAGAL: {exc}")
        return 1
    if "{{" in text:
        print("GAGAL: placeholder tersisa (format salah?)")
        return 1
    out = ROOT / spec["output"]
    out.write_text(HEADER + text, encoding="utf-8")
    print(f"Ditulis: {out.relative_to(ROOT)} ({len(facts.used)} angka dari laporan/konfigurasi)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
