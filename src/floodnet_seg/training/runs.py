"""Lokasi & status berkas satu run (model x seed) di ``results/runs/<model>/seed<k>/`` (PRD §7.3, §10).

Isi folder run (dibuat program, jangan diedit manual - aturan keras #6):
    run_info.json                  info sistem, versi, hash, status, epoch terbaik
    history.csv                    satu baris per epoch (loss latih, metrik val)
    last.pt                        checkpoint terakhir untuk melanjutkan (dihapus setelah selesai)
    best.pt                        bobot dengan mIoU val terbaik (dipakai untuk test)
    test_metrics.csv               metrik ringkas test (ditulis TERAKHIR = tanda run selesai)
    test_class_metrics.csv         IoU/Dice/recall/presisi per kelas pada test
    test_per_image.csv             mIoU & akurasi piksel per foto test
    test_confusion.npy             confusion matrix gabungan test
    test_confusion_per_image.npz   confusion matrix per foto (bahan bootstrap)
    predictions/<stem>.png         prediksi ID kelas per foto test
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.splits import split_list_hash

RUNS_DIRNAME = "runs"
STATUS_TRAINING = "training"
STATUS_TRAINED = "trained"
# Kunci train yang hanya soal kecepatan/disk, bukan isi eksperimen: boleh diubah saat run dilanjutkan.
# (Jumlah proses pemuat data ada di bagian `loader`, yang memang tidak termasuk sidik run.)
_RUNTIME_ONLY_TRAIN_KEYS = ("cudnn_benchmark", "keep_last_checkpoint")


class TrainingError(RuntimeError):
    """Run tidak bisa dimulai/dilanjutkan dengan aman."""


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def info(self) -> Path:
        return self.root / "run_info.json"

    @property
    def history(self) -> Path:
        return self.root / "history.csv"

    @property
    def last(self) -> Path:
        return self.root / "last.pt"

    @property
    def best(self) -> Path:
        return self.root / "best.pt"

    @property
    def test_metrics(self) -> Path:
        return self.root / "test_metrics.csv"

    @property
    def test_class_metrics(self) -> Path:
        return self.root / "test_class_metrics.csv"

    @property
    def test_per_image(self) -> Path:
        return self.root / "test_per_image.csv"

    @property
    def test_confusion(self) -> Path:
        return self.root / "test_confusion.npy"

    @property
    def test_confusion_per_image(self) -> Path:
        return self.root / "test_confusion_per_image.npz"

    @property
    def predictions(self) -> Path:
        return self.root / "predictions"


def run_paths(cfg: ProjectConfig, model_name: str, seed: int) -> RunPaths:
    return RunPaths(cfg.base.paths.results_root / RUNS_DIRNAME / model_name / f"seed{seed}")


def experiment_runs(cfg: ProjectConfig) -> list[tuple[str, int]]:
    """Semua run sesuai urutan PRD §8: seed di luar, model di dalam (M1-s42, M2-s42, M3-s42, lalu s43, ...)."""
    return [(model, seed) for seed in cfg.base.experiment.seeds for model in cfg.base.experiment.models]


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run_fingerprint(cfg: ProjectConfig, model_name: str, seed: int, pretrained: bool) -> dict[str, Any]:
    """Semua hal yang menentukan isi sebuah run. Bila berubah, run lama tidak boleh dilanjutkan."""
    train = asdict(cfg.base.train)
    for key in _RUNTIME_ONLY_TRAIN_KEYS:
        train.pop(key)
    payload: dict[str, Any] = {
        "model": asdict(cfg.model(model_name)),
        "seed": seed,
        "pretrained": pretrained,
        "train": train,
        "augment": asdict(cfg.base.augment),
        "preprocess": asdict(cfg.base.preprocess),
        "ignore_index": cfg.base.dataset.ignore_index,
        "classes": [(c.id, c.name) for c in cfg.classes.ordered()],
        "split_list_sha256": {s: split_list_hash(cfg.base.paths.splits_dir, s) for s in cfg.base.dataset.splits},
    }
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return {"sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "split_list_sha256": payload["split_list_sha256"]}


@dataclass(frozen=True)
class RunStatus:
    model: str
    seed: int
    state: str                  # belum / berjalan / dilatih / selesai
    epochs_done: int
    max_epochs: int
    best_epoch: int | None
    best_val_miou: float | None
    test_miou: float | None


STATE_NOT_STARTED = "belum"
STATE_RUNNING = "berjalan/terputus"
STATE_TRAINED = "dilatih"
STATE_DONE = "selesai"


def run_status(cfg: ProjectConfig, model_name: str, seed: int) -> RunStatus:
    paths = run_paths(cfg, model_name, seed)
    info = read_json(paths.info)
    max_epochs = cfg.base.train.max_epochs
    if info is None:
        return RunStatus(model_name, seed, STATE_NOT_STARTED, 0, max_epochs, None, None, None)
    test_miou = None
    if paths.test_metrics.is_file():
        state = STATE_DONE
        test_miou = info.get("test", {}).get("miou")
    elif info.get("status") == STATUS_TRAINED:
        state = STATE_TRAINED
    else:
        state = STATE_RUNNING
    return RunStatus(model_name, seed, state, int(info.get("epochs_done", 0)), max_epochs,
                     info.get("best_epoch"), info.get("best_val_miou"), test_miou)
