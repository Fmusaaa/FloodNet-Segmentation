"""Tes smoke (PRD §11.1 `test_smoke`): `floodnet all --smoke` jalan ujung ke ujung pada data sintetis 10 kelas."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from floodnet_seg.cli import main
from floodnet_seg.config import load_config
from floodnet_seg.smoke import smoke_config
from floodnet_seg.training.runs import STATE_DONE, experiment_runs, run_paths, run_status


def test_all_smoke_end_to_end(config_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--config-dir", str(config_copy), "all", "--smoke"]) == 0
    assert "SMOKE LULUS" in capsys.readouterr().out
    scfg = smoke_config(load_config(config_copy))
    runs = experiment_runs(scfg)
    assert len(runs) == len(scfg.base.experiment.models) * len(scfg.base.smoke.seeds)
    assert all(run_status(scfg, m, s).state == STATE_DONE for m, s in runs)
    # Hasil smoke terpisah dari results/ asli.
    assert scfg.base.paths.results_root == config_copy.parent / "results_smoke"

    # F4: laporan lengkap dibangun dari hasil smoke, dan angkanya cocok dengan hitungan ulang mandiri.
    report = scfg.base.paths.results_root / "report"
    text = (report / "RINGKASAN.md").read_text(encoding="utf-8")
    assert "test lengkap: ya" in text
    for h in ("H1", "H2", "H3", "H4", "H5"):
        assert f"| {h} |" in text
    for name in ("T0_status_run", "T1_utama", "T2_per_kelas", "T2b_tertukar", "T3_statistik", "T4_efisiensi",
                 "T5_kasus_gagal", "T6_data"):
        assert (report / "tables" / f"{name}.csv").is_file(), name
    n_models = len(scfg.base.experiment.models)
    assert len(list((report / "figures").glob("*.png"))) == 6 + n_models  # G2-G7 + G8 per model

    with (report / "tables" / "T1_utama.csv").open(encoding="utf-8") as fh:
        t1 = {row["model_id"]: row for row in csv.DictReader(fh)}
    for model in scfg.base.experiment.models:
        mious = []
        for seed in scfg.base.smoke.seeds:
            cm = np.load(run_paths(scfg, model, seed).test_confusion).astype(np.float64)
            tp = np.diag(cm)
            union = cm.sum(axis=0) + cm.sum(axis=1) - tp
            mious.append(np.nanmean(np.where(union > 0, tp / np.where(union > 0, union, 1), np.nan)))
        row = t1[scfg.model(model).id]
        assert float(row["miou_mean"]) == pytest.approx(np.mean(mious))
        assert float(row["miou_sd"]) == pytest.approx(np.std(mious, ddof=1))
        assert float(row["miou_ci_low"]) <= float(row["miou_ci_high"])
