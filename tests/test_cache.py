"""Tes `floodnet cache` (PRD §5.4) pada data sintetis."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from floodnet_seg.config import ConfigError, load_config
from floodnet_seg.data.cache import CacheError, cache_paths, read_manifest, run_cache
from floodnet_seg.data.check import run_check
from tests.conftest import read_yaml, unverify_classes, verify_classes, write_yaml

SMALL_W, SMALL_H, SMALL_CROP = 32, 24, 16


def _shrink_cache(config_dir: Path, width: int = SMALL_W, height: int = SMALL_H) -> None:
    raw = read_yaml(config_dir / "base.yaml")
    raw["preprocess"]["cache_width"] = width
    raw["preprocess"]["cache_height"] = height
    raw["train"]["crop_size"] = SMALL_CROP
    write_yaml(config_dir / "base.yaml", raw)


def test_cache_requires_verified_classes(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, _ = synthetic_project
    _shrink_cache(config_dir)
    unverify_classes(config_dir)
    cfg = load_config(config_dir)
    run_check(cfg, num_workers=1, progress=False)
    with pytest.raises(ConfigError, match="belum diverifikasi"):
        run_cache(cfg, num_workers=1, progress=False)


def test_cache_writes_resized_pairs_and_resumes(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, stems = synthetic_project
    _shrink_cache(config_dir)
    verify_classes(config_dir)
    cfg = load_config(config_dir)
    run_check(cfg, num_workers=1, progress=False)

    result = run_cache(cfg, num_workers=1, progress=False)
    assert result.counts == {"train": (4, 4), "val": (2, 2), "test": (2, 2)}
    image_path, mask_path = cache_paths(cfg.base.paths.cache_root, "train", stems["train"][0],
                                        cfg.base.preprocess.cache_image_ext)
    with Image.open(image_path) as img:
        assert img.size == (SMALL_W, SMALL_H)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    assert mask.shape == (SMALL_H, SMALL_W) and mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()) <= set(range(10))   # nearest: tidak ada nilai campuran
    manifest = read_manifest(cfg.base.paths.cache_root)
    assert manifest is not None and manifest["status"] == "complete"
    assert not list(cfg.base.paths.cache_root.rglob("*.tmp.*"))

    # Dijalankan ulang: tidak ada yang ditulis ulang (bisa dilanjutkan).
    again = run_cache(cfg, num_workers=1, progress=False)
    assert again.counts == {"train": (4, 0), "val": (2, 0), "test": (2, 0)}


def test_cache_rejects_changed_settings(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, _ = synthetic_project
    _shrink_cache(config_dir)
    verify_classes(config_dir)
    run_check(load_config(config_dir), num_workers=1, progress=False)
    run_cache(load_config(config_dir), num_workers=1, progress=False)

    _shrink_cache(config_dir, width=40, height=30)
    with pytest.raises(CacheError, match="pengaturan"):
        run_cache(load_config(config_dir), num_workers=1, progress=False)
