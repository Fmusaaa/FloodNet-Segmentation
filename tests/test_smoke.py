"""Tes smoke (PRD §11.1 `test_smoke`): `floodnet all --smoke` jalan ujung ke ujung pada data sintetis 10 kelas."""

from __future__ import annotations

from pathlib import Path

import pytest

from floodnet_seg.cli import main
from floodnet_seg.config import load_config
from floodnet_seg.smoke import smoke_config
from floodnet_seg.training.runs import STATE_DONE, experiment_runs, run_status


def test_all_smoke_end_to_end(config_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--config-dir", str(config_copy), "all", "--smoke"]) == 0
    assert "SMOKE LULUS" in capsys.readouterr().out
    scfg = smoke_config(load_config(config_copy))
    runs = experiment_runs(scfg)
    assert len(runs) == len(scfg.base.experiment.models) * len(scfg.base.smoke.seeds)
    assert all(run_status(scfg, m, s).state == STATE_DONE for m, s in runs)
    # Hasil smoke terpisah dari results/ asli.
    assert scfg.base.paths.results_root == config_copy.parent / "results_smoke"
