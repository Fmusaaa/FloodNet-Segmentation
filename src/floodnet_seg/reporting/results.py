"""Kumpulkan hasil mentah semua run untuk laporan. Hanya MEMBACA (aturan keras #6), tanpa PyTorch.

Sumber per run (``results/runs/<model>/seed<k>/``): ``run_info.json``, ``history.csv``, dan bila test sudah
dievaluasi: ``test_confusion.npy`` dan ``test_confusion_per_image.npz``. Sumber lain: hasil
`floodnet efficiency`, statistik kelas dari `floodnet check`, dan daftar split.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.splits import read_split_list, split_list_path, stem_sort_key
from floodnet_seg.training.runs import STATUS_TRAINED, experiment_runs, read_json, run_paths

EFFICIENCY_DIRNAME = "efficiency"
EFFICIENCY_CSV = "efficiency.csv"
EFFICIENCY_INFO = "efficiency_info.json"
CLASS_STATS_CSV = "class_stats.csv"   # ditulis `floodnet check`


class ReportError(RuntimeError):
    """Hasil mentah tidak konsisten sehingga laporan tidak bisa dibangun dengan aman."""


def efficiency_dir(cfg: ProjectConfig) -> Path:
    return cfg.base.paths.results_root / EFFICIENCY_DIRNAME


@dataclass
class TestOutputs:
    """Keluaran `floodnet evaluate` satu run, urut menurut ``stems``."""

    confusion: np.ndarray        # C x C gabungan seluruh test
    per_image: np.ndarray        # N x C x C
    stems: list[str]


@dataclass
class RunResult:
    model: str
    seed: int
    info: dict[str, Any]
    history: dict[str, np.ndarray]           # kolom history.csv
    test: TestOutputs | None

    @property
    def trained(self) -> bool:
        return self.info.get("status") == STATUS_TRAINED


@dataclass
class ExperimentResults:
    models: list[str]
    seeds: list[int]
    runs: dict[tuple[str, int], RunResult]
    missing: list[tuple[str, int]]                       # belum ada run_info.json
    test_stems: list[str] | None                         # urutan foto test bersama, bila test lengkap
    efficiency: list[dict[str, Any]] | None = None
    efficiency_info: dict[str, Any] = field(default_factory=dict)
    class_stats: list[dict[str, Any]] | None = None
    split_counts: dict[str, int] = field(default_factory=dict)

    @property
    def all_trained(self) -> bool:
        return not self.missing and all(r.trained for r in self.runs.values())

    @property
    def test_complete(self) -> bool:
        """Semua run sudah dilatih DAN dievaluasi pada test."""
        return self.all_trained and all(r.test is not None for r in self.runs.values())

    def run(self, model: str, seed: int) -> RunResult:
        return self.runs[(model, seed)]


def _read_history(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    return {key: np.array([float(r[key]) if r[key] != "" else np.nan for r in rows]) for key in rows[0]}


def _read_test(cfg: ProjectConfig, model: str, seed: int) -> TestOutputs | None:
    paths = run_paths(cfg, model, seed)
    if not paths.test_metrics.is_file():  # ditulis paling akhir oleh evaluate = tanda evaluasi lengkap
        return None
    confusion = np.load(paths.test_confusion)
    with np.load(paths.test_confusion_per_image) as npz:
        per_image = npz["confusion"]
        stems = [str(s) for s in npz["stems"]]
    order = sorted(range(len(stems)), key=lambda i: stem_sort_key(stems[i]))
    per_image = per_image[order]
    stems = [stems[i] for i in order]
    if not np.array_equal(per_image.sum(axis=0), confusion):
        raise ReportError(f"{paths.root}: jumlah confusion per foto tidak sama dengan confusion gabungan")
    return TestOutputs(confusion=confusion, per_image=per_image, stems=stems)


def read_efficiency(cfg: ProjectConfig) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Hasil `floodnet efficiency`; None bila belum diukur."""
    path = efficiency_dir(cfg) / EFFICIENCY_CSV
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        rows: list[dict[str, Any]] = list(csv.DictReader(fh))
    info_path = efficiency_dir(cfg) / EFFICIENCY_INFO
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    return rows, info


def read_class_stats(cfg: ProjectConfig) -> list[dict[str, Any]] | None:
    """Statistik kelas per split dari `floodnet check`; None bila belum ada."""
    path = cfg.base.paths.data_report_dir / CLASS_STATS_CSV
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_failure_notes(cfg: ProjectConfig) -> dict[str, str]:
    """Dugaan penyebab kasus gagal per foto test (kunci = nama foto); kosong bila berkas belum ada."""
    path = cfg.base.paths.failure_notes
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ReportError(f"{path}: isi harus pemetaan nama foto -> dugaan penyebab")
    return {str(stem): " ".join(str(text).split()) for stem, text in data.items()}


LITERATURE_FIELDS = ("ref", "model", "classes", "split", "input", "eval_split", "miou", "source", "note")


def read_literature(cfg: ProjectConfig) -> list[dict[str, Any]]:
    """Baris T7 dari ``paths.literature`` (angka paper lain, dicatat manual saat F7); kosong bila belum ada."""
    path = cfg.base.paths.literature
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or []
    if not isinstance(data, list):
        raise ReportError(f"{path}: isi harus daftar baris literatur")
    rows = []
    for i, row in enumerate(data):
        missing = [k for k in LITERATURE_FIELDS if k not in row]
        if missing:
            raise ReportError(f"{path}: baris {i + 1} kekurangan kunci {missing}")
        rows.append({k: (" ".join(str(row[k]).split()) if isinstance(row[k], str) else row[k]) for k in LITERATURE_FIELDS})
    return rows


def collect_results(cfg: ProjectConfig) -> ExperimentResults:
    """Baca semua hasil mentah eksperimen. Tidak menulis apa pun."""
    runs: dict[tuple[str, int], RunResult] = {}
    missing: list[tuple[str, int]] = []
    for model, seed in experiment_runs(cfg):
        paths = run_paths(cfg, model, seed)
        info = read_json(paths.info)
        if info is None:
            missing.append((model, seed))
            continue
        runs[(model, seed)] = RunResult(model, seed, info, _read_history(paths.history),
                                        _read_test(cfg, model, seed))
    results = ExperimentResults(
        models=list(cfg.base.experiment.models), seeds=list(cfg.base.experiment.seeds), runs=runs,
        missing=missing, test_stems=None,
    )
    if results.test_complete:
        stems = next(iter(runs.values())).test.stems  # type: ignore[union-attr]
        for run in runs.values():
            assert run.test is not None
            if run.test.stems != stems:
                raise ReportError(f"Daftar foto test {run.model} seed {run.seed} berbeda dari run lain")
        results.test_stems = stems
    eff = read_efficiency(cfg)
    if eff is not None:
        results.efficiency, results.efficiency_info = eff
    results.class_stats = read_class_stats(cfg)
    for split in cfg.base.dataset.splits:
        if split_list_path(cfg.base.paths.splits_dir, split).is_file():
            results.split_counts[split] = len(read_split_list(cfg.base.paths.splits_dir, split))
    return results
