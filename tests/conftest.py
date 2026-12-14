"""Fixture bersama untuk pytest."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from floodnet_seg.config import DEFAULT_CONFIG_DIR, load_config
from floodnet_seg.utils.synthetic import SyntheticSpec, make_synthetic_floodnet

# Warna palet resmi FloodNet (dipakai sebagai data tes; ID 0-9 sesuai urutan README).
TEST_NAMES = ["Background", "Building Flooded", "Building Non-Flooded", "Road Flooded", "Road Non-Flooded",
              "Water", "Tree", "Vehicle", "Pool", "Grass"]
TEST_COLORS = [(0, 0, 0), (255, 0, 0), (180, 120, 120), (160, 150, 20), (140, 140, 140),
               (61, 230, 250), (0, 82, 255), (255, 0, 245), (255, 235, 0), (4, 250, 7)]


@pytest.fixture
def config_copy(tmp_path: Path) -> Path:
    """Salinan configs/ di folder sementara, aman untuk diubah oleh tes.

    Akar proyek tes = ``tmp_path``, jadi semua path data/hasil juga di folder sementara.
    """
    target = tmp_path / "configs"
    shutil.copytree(DEFAULT_CONFIG_DIR, target)
    return target


def synthetic_spec(counts: dict[str, int] | None = None) -> SyntheticSpec:
    return SyntheticSpec(
        counts=counts or {"train": 4, "val": 2, "test": 2},
        width=64,
        height=48,
        color_mask_size=32,
        class_names=dict(enumerate(TEST_NAMES)),
        class_colors=dict(enumerate(TEST_COLORS)),
        seed=0,
        noise_std=8.0,
        jpeg_quality=95,
    )


@pytest.fixture
def synthetic_project(config_copy: Path) -> tuple[Path, dict[str, list[str]]]:
    """Proyek sementara berisi data sintetis 10 kelas. Mengembalikan (folder configs, stem per split)."""
    stems = make_synthetic_floodnet(load_config(config_copy).base, synthetic_spec())
    return config_copy, stems


def unverify_classes(config_dir: Path) -> None:
    """Kembalikan classes.yaml ke keadaan sebelum Fase 2 (ID & warna kosong)."""
    path = config_dir / "classes.yaml"
    raw = read_yaml(path)
    raw["verified"] = False
    raw["verification_note"] = None
    for cls in raw["classes"]:
        cls["id"] = None
        cls["color"] = None
    write_yaml(path, raw)


def verify_classes(config_dir: Path, ids: list[int] | None = None) -> None:
    """Isi classes.yaml seperti hasil verifikasi Fase 2 (default ID 0-9 sesuai urutan README)."""
    path = config_dir / "classes.yaml"
    raw = read_yaml(path)
    raw["verified"] = True
    raw["verification_note"] = "tes: diverifikasi dari data sintetis"
    for cls, class_id in zip(raw["classes"], ids or list(range(10))):
        cls["id"] = class_id
        cls["color"] = list(TEST_COLORS[class_id])
    write_yaml(path, raw)


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def write_yaml(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
