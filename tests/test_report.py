"""Tes analisis & laporan F4 (PRD §13): fungsi bantu dengan hitungan tangan + laporan parsial sebelum test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from floodnet_seg.config import load_config
from floodnet_seg.reporting.analysis import (
    KIND_DECODER,
    KIND_ENCODER,
    KIND_MAIN,
    comparison_kind,
    group_leak,
    pick_examples,
    spread,
    top_confused_pairs,
)
from floodnet_seg.reporting.results import ReportError, read_failure_notes, read_literature
from floodnet_seg.reporting.tables import literature_table
from floodnet_seg.reporting.summary import build_report


def test_comparison_kinds_from_config() -> None:
    cfg = load_config()
    kinds = {tuple(pair): comparison_kind(cfg, *pair) for pair in cfg.base.stats.comparisons}
    assert kinds == {("m1_unet_r34", "m2_deeplab_r50"): KIND_MAIN,
                     ("m1_unet_r34", "m3_deeplab_r34"): KIND_DECODER,
                     ("m3_deeplab_r34", "m2_deeplab_r50"): KIND_ENCODER}


def test_top_confused_pairs_uses_row_share() -> None:
    cm = np.array([[90, 10, 0], [5, 0, 5], [0, 1, 99]])
    pairs = top_confused_pairs(cm, 3)
    # Kelas 1: 5 dari 10 piksel -> 0 (50%) dan -> 2 (50%); kelas 0 -> 1: 10%; kelas 2 -> 1: 1%.
    assert [(p.true_id, p.pred_id) for p in pairs][:2] in ([(1, 2), (1, 0)], [(1, 0), (1, 2)])
    assert pairs[0].share == pytest.approx(0.5)
    assert (pairs[2].true_id, pairs[2].pred_id, pairs[2].pixels) == (0, 1, 10)


def test_group_leak_hand_example() -> None:
    cm = np.zeros((4, 4))
    cm[1, 1], cm[1, 2], cm[3, 2], cm[3, 3] = 6, 2, 1, 1   # kelompok A = {1, 3}, B = {2}
    assert group_leak(cm, (1, 3), (2,)) == pytest.approx(3 / 10)
    assert np.isnan(group_leak(cm, (0,), (2,)))          # kelas 0 tidak punya piksel


def test_pick_examples_even_and_without_extremes() -> None:
    stems = [f"s{i}" for i in range(9)]
    scores = np.arange(9, dtype=float)[::-1]           # s8 terburuk, s0 terbaik
    picked = pick_examples(scores, stems, 3)
    assert len(picked) == 3 and "s8" not in picked and "s0" not in picked
    assert pick_examples(scores[:2], stems[:2], 3) == ["s1", "s0"]


def test_spread_sd_uses_ddof1() -> None:
    s = spread([0.6, 0.7, 0.8])
    assert s.mean == pytest.approx(0.7) and s.sd == pytest.approx(0.1)
    assert np.isnan(spread([0.5]).sd)


def test_partial_report_before_training(config_copy: Path) -> None:
    """Belum ada run: laporan tetap dibangun, jujur menandai test & efisiensi belum ada."""
    cfg = load_config(config_copy)
    out = build_report(cfg, log=lambda _: None)
    text = out.summary.read_text(encoding="utf-8")
    assert not out.test_complete
    assert "test lengkap: belum" in text
    assert "menunggu `floodnet evaluate`" in text and "menunggu `floodnet efficiency`" in text
    assert (out.folder / "tables" / "T0_status_run.csv").is_file()


def test_failure_notes_read_from_author_file(config_copy: Path) -> None:
    cfg = load_config(config_copy)
    path = cfg.base.paths.failure_notes
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('"7450": >-\n  air dilabel\n  Background\n8784: kolam\n', encoding="utf-8")
    assert read_failure_notes(cfg) == {"7450": "air dilabel Background", "8784": "kolam"}
    path.unlink()
    assert read_failure_notes(cfg) == {}


def test_literature_rows_and_table(config_copy: Path) -> None:
    cfg = load_config(config_copy)
    path = cfg.base.paths.literature
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("- {ref: a, model: PSPNet, classes: 9, split: s, input: 713, eval_split: test, miou: 79.69,\n"
                    "   source: Tabel 4, note: '9   kelas'}\n", encoding="utf-8")
    rows = read_literature(cfg)
    assert rows[0]["note"] == "9 kelas" and rows[0]["miou"] == 79.69
    table = literature_table(cfg, rows, None, {})
    assert table.rows[0][6] == 79.69 and "79.69" in table.markdown()
    path.write_text("- {ref: a, model: x}\n", encoding="utf-8")
    with pytest.raises(ReportError, match="kekurangan"):
        read_literature(cfg)
    path.unlink()
    assert read_literature(cfg) == []
