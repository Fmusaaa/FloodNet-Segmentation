"""Tes antarmuka perintah `floodnet` (Fase 1: bantuan, `config`, dan perintah yang belum dibangun)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from floodnet_seg.cli import HANDLERS, main
from tests.conftest import read_yaml, write_yaml


def test_help_lists_all_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in HANDLERS:
        assert command in out


@pytest.mark.parametrize("command", list(HANDLERS))
def test_subcommand_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0


def test_config_command_prints_hash(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config"]) == 0
    out = capsys.readouterr().out
    assert "Hash konfigurasi" in out
    assert "m2_deeplab_r50" in out


def test_report_without_results_still_builds(config_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Belum ada run sama sekali: laporan tetap dibangun dan jujur menyebut test belum ada."""
    assert main(["--config-dir", str(config_copy), "report"]) == 0
    assert "test lengkap: belum" in capsys.readouterr().out


def test_train_requires_model_or_all() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["train"])
    assert exc.value.code == 2


def test_invalid_config_exit_code(config_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = read_yaml(config_copy / "base.yaml")
    del raw["stats"]
    write_yaml(config_copy / "base.yaml", raw)
    assert main(["--config-dir", str(config_copy), "config"]) == 2
    assert "Konfigurasi tidak valid" in capsys.readouterr().err


def test_module_entry_point() -> None:
    """`python -m floodnet_seg --help` berjalan sebagai proses terpisah."""
    result = subprocess.run(
        [sys.executable, "-m", "floodnet_seg", "--help"], capture_output=True, text=True, encoding="utf-8"
    )
    assert result.returncode == 0
    assert "floodnet" in result.stdout
