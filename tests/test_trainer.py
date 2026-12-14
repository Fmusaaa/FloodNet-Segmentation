"""Tes trainer & evaluasi: lanjut-run identik dengan run tak terputus, jadwal lr, berkas hasil."""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from floodnet_seg.config import ProjectConfig, load_config
from floodnet_seg.smoke import prepare_smoke_data, smoke_config
from floodnet_seg.training.predict import evaluate_test_run
from floodnet_seg.training.runs import (
    STATE_DONE,
    STATE_RUNNING,
    STATUS_TRAINED,
    TrainingError,
    read_json,
    run_paths,
    run_status,
)
from floodnet_seg.training.trainer import WarmupCosine, train_run

MODEL = "m1_unet_r34"
SEED = 42
CPU = torch.device("cpu")  # CPU: hasil bit-identik, jadi lanjut-run bisa dibandingkan persis


def _quiet(_: str) -> None:
    pass


@pytest.fixture(scope="module")
def smoke_cfg(tmp_path_factory: pytest.TempPathFactory) -> ProjectConfig:
    """Data sintetis + check + cache sekali untuk semua tes di modul ini."""
    import shutil

    from floodnet_seg.config import DEFAULT_CONFIG_DIR

    root = tmp_path_factory.mktemp("proj")
    shutil.copytree(DEFAULT_CONFIG_DIR, root / "configs")
    cfg = smoke_config(load_config(root / "configs"))
    cfg = dataclasses.replace(cfg, base=dataclasses.replace(
        cfg.base, train=dataclasses.replace(cfg.base.train, max_epochs=3, keep_last_checkpoint=True)))
    prepare_smoke_data(cfg)
    return cfg


def _with_results(cfg: ProjectConfig, results_root: Path) -> ProjectConfig:
    paths = dataclasses.replace(cfg.base.paths, results_root=results_root)
    return dataclasses.replace(cfg, base=dataclasses.replace(cfg.base, paths=paths))


def _history(cfg: ProjectConfig) -> list[dict[str, str]]:
    with run_paths(cfg, MODEL, SEED).history.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_warmup_cosine_schedule() -> None:
    sched = WarmupCosine(warmup_steps=4, total_steps=20)
    values = [sched(s) for s in range(20)]
    assert values[0] == 0.25 and values[3] == 1.0
    assert all(a >= b for a, b in zip(values[3:], values[4:]))  # turun setelah warmup
    assert values[-1] < 0.05


def test_resume_matches_uninterrupted_run(smoke_cfg: ProjectConfig, tmp_path: Path) -> None:
    """Run yang terputus setelah epoch 1 lalu dilanjutkan = run tanpa putus (di CPU, bit-identik)."""
    straight = _with_results(smoke_cfg, tmp_path / "straight")
    resumed = _with_results(smoke_cfg, tmp_path / "resumed")
    train_run(straight, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)

    partial = train_run(resumed, MODEL, SEED, pretrained=False, device=CPU, epoch_limit=1, log=_quiet)
    assert partial.status != STATUS_TRAINED and partial.epochs_done == 1
    assert run_status(resumed, MODEL, SEED).state == STATE_RUNNING
    assert run_paths(resumed, MODEL, SEED).last.is_file()
    train_run(resumed, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)

    a, b = _history(straight), _history(resumed)
    assert len(a) == len(b) == 3
    for row_a, row_b in zip(a, b):
        for key in ("train_loss", "val_miou", "val_loss", "lr"):
            assert row_a[key] == row_b[key], key
    best_a = torch.load(run_paths(straight, MODEL, SEED).best, weights_only=False)
    best_b = torch.load(run_paths(resumed, MODEL, SEED).best, weights_only=False)
    assert best_a["epoch"] == best_b["epoch"]
    for key, value in best_a["model"].items():
        assert torch.equal(value, best_b["model"][key]), key


def test_finished_run_is_skipped_and_info_complete(smoke_cfg: ProjectConfig, tmp_path: Path) -> None:
    cfg = _with_results(smoke_cfg, tmp_path)
    first = train_run(cfg, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)
    again = train_run(cfg, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)
    assert not first.skipped and again.skipped
    info = read_json(run_paths(cfg, MODEL, SEED).info)
    assert info is not None and info["status"] == STATUS_TRAINED
    for key in ("system", "git", "fingerprint", "config_hash", "best_epoch", "best_val_miou", "stop_reason",
                "n_parameters", "train_seconds"):
        assert key in info, key
    assert info["fingerprint"]["split_list_sha256"].keys() == {"train", "val", "test"}


def test_changed_config_blocks_resume(smoke_cfg: ProjectConfig, tmp_path: Path) -> None:
    cfg = _with_results(smoke_cfg, tmp_path)
    train_run(cfg, MODEL, SEED, pretrained=False, device=CPU, epoch_limit=1, log=_quiet)
    tr = cfg.base.train
    changed = dataclasses.replace(cfg, base=dataclasses.replace(cfg.base, train=dataclasses.replace(
        tr, optimizer=dataclasses.replace(tr.optimizer, lr=tr.optimizer.lr * 2))))
    with pytest.raises(TrainingError, match="berubah"):
        train_run(changed, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)
    # Mengganti jumlah proses pemuat data tidak mengubah eksperimen -> tetap boleh dilanjutkan.
    loader = dataclasses.replace(cfg.base.loader, train_workers=2, eval_workers=1)
    workers = dataclasses.replace(cfg, base=dataclasses.replace(cfg.base, loader=loader))
    assert train_run(workers, MODEL, SEED, pretrained=False, device=CPU, epoch_limit=2, log=_quiet).epochs_done == 2


def test_missing_best_is_repaired_on_resume(smoke_cfg: ProjectConfig, tmp_path: Path) -> None:
    """Terputus setelah last.pt tersimpan tetapi sebelum best.pt -> best.pt ditulis ulang saat lanjut."""
    cfg = _with_results(smoke_cfg, tmp_path)
    train_run(cfg, MODEL, SEED, pretrained=False, device=CPU, epoch_limit=1, log=_quiet)
    paths = run_paths(cfg, MODEL, SEED)
    paths.best.unlink()
    train_run(cfg, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)
    assert paths.best.is_file()


def test_evaluate_test_run_writes_results_once(smoke_cfg: ProjectConfig, tmp_path: Path) -> None:
    cfg = _with_results(smoke_cfg, tmp_path)
    with pytest.raises(TrainingError, match="belum selesai"):
        evaluate_test_run(cfg, MODEL, SEED, device=CPU, log=_quiet)
    train_run(cfg, MODEL, SEED, pretrained=False, device=CPU, log=_quiet)
    summary = evaluate_test_run(cfg, MODEL, SEED, device=CPU, log=_quiet)
    paths = run_paths(cfg, MODEL, SEED)
    n_test = cfg.base.smoke.counts["test"]
    assert 0.0 <= summary["miou"] <= 1.0
    assert len(list(paths.predictions.glob("*.png"))) == n_test
    per_image = np.load(paths.test_confusion_per_image)
    assert per_image["confusion"].shape == (n_test, 10, 10)
    np.testing.assert_array_equal(per_image["confusion"].sum(axis=0), np.load(paths.test_confusion))
    pixels = cfg.base.preprocess.cache_width * cfg.base.preprocess.cache_height
    assert np.load(paths.test_confusion).sum() == n_test * pixels  # semua piksel test dinilai
    assert run_status(cfg, MODEL, SEED).state == STATE_DONE
    stamp = paths.test_metrics.stat().st_mtime_ns
    evaluate_test_run(cfg, MODEL, SEED, device=CPU, log=_quiet)  # kedua kali: dilewati
    assert paths.test_metrics.stat().st_mtime_ns == stamp
    assert not math.isnan(read_json(paths.info)["test"]["miou"])  # type: ignore[index]


def test_batch_loader_identical_with_and_without_workers(smoke_cfg: ProjectConfig) -> None:
    """Urutan & isi batch tidak bergantung pada jumlah proses pemuat (augmentasi ditentukan seed, epoch, indeks)."""
    from floodnet_seg.data.dataset import EpochSampler, make_dataset
    from floodnet_seg.data.loader import BatchLoader
    from floodnet_seg.data.transforms import Normalizer, TrainTransform

    pp, tr = smoke_cfg.base.preprocess, smoke_cfg.base.train
    transform = TrainTransform(smoke_cfg.base.augment, tr.crop_size, 255,
                               Normalizer(pp.normalize_mean, pp.normalize_std))
    dataset = make_dataset(smoke_cfg, "train", transform, seed=SEED)
    results = []
    for workers in (0, 2):
        with BatchLoader(dataset, 3, sampler=EpochSampler(len(dataset), SEED), drop_last=True,
                         workers=workers, prefetch_per_worker=1) as loader:
            loader.set_epoch(5)
            batches = list(loader)
            assert len(batches) == len(loader) == len(dataset) // 3
            results.append(batches)
    for (x0, y0, i0), (x2, y2, i2) in zip(*results):
        assert i0 == i2
        assert torch.equal(x0, x2) and torch.equal(y0, y2)
        assert x0.dtype == torch.float32 and y0.dtype == torch.int64


def test_dataset_module_does_not_import_torch() -> None:
    """Proses pemuat data hanya mengimpor dataset.py; bila modul ini menarik PyTorch, tiap proses
    memesan ±1,5 GB memori virtual dan training gagal di Windows (temuan F3)."""
    import subprocess
    import sys

    code = "import sys, floodnet_seg.data.dataset; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
