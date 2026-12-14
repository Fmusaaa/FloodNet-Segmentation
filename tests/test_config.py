"""Tes pemuat konfigurasi: nilai PRD terkunci dan kesalahan konfigurasi ditolak."""

from __future__ import annotations

from pathlib import Path

import pytest

from floodnet_seg.config import ConfigError, load_config
from tests.conftest import TEST_COLORS, TEST_NAMES, read_yaml, unverify_classes, write_yaml


def test_real_config_matches_prd() -> None:
    """Angka di configs/ sesuai keputusan PRD §7, §8, §17 (dan penyesuaian §20)."""
    cfg = load_config()
    base = cfg.base
    assert base.experiment.models == ("m1_unet_r34", "m2_deeplab_r50", "m3_deeplab_r34")
    assert base.experiment.seeds == (42, 43, 44)
    assert base.train.crop_size == 512
    assert base.train.batch_size == 4
    assert base.train.max_epochs == 100
    assert base.train.optimizer.name == "adamw"
    assert base.train.optimizer.lr == pytest.approx(3e-4)
    assert base.train.optimizer.weight_decay == pytest.approx(1e-4)
    assert base.train.scheduler.warmup_epochs == 3
    assert base.train.early_stopping.monitor == "val_miou"
    assert base.train.early_stopping.patience == 20
    assert base.train.loss.ce_class_weights is False
    assert (base.preprocess.cache_width, base.preprocess.cache_height) == (1024, 768)
    assert base.dataset.expected_counts == {"train": 1445, "val": 450, "test": 448}
    assert base.stats.bootstrap_resamples == 2000
    assert base.stats.correction == "holm"
    assert len(base.stats.comparisons) == 3
    assert cfg.classes.num_classes == 10


def test_models_match_prd() -> None:
    cfg = load_config()
    expected = {
        "m1_unet_r34": ("M1", "Unet", "resnet34"),
        "m2_deeplab_r50": ("M2", "DeepLabV3Plus", "resnet50"),
        "m3_deeplab_r34": ("M3", "DeepLabV3Plus", "resnet34"),
    }
    for name, (model_id, arch, encoder) in expected.items():
        m = cfg.model(name)
        assert (m.id, m.architecture, m.encoder_name) == (model_id, arch, encoder)
        assert m.encoder_weights == "imagenet"


def test_control_differs_from_m2_only_in_encoder() -> None:
    """K3: M3 adalah kontrol yang sah hanya bila decoder-nya identik dengan M2."""
    cfg = load_config()
    m2, m3 = cfg.model("m2_deeplab_r50"), cfg.model("m3_deeplab_r34")
    assert m3.architecture == m2.architecture
    assert m3.arch_params == m2.arch_params
    assert m3.encoder_weights == m2.encoder_weights
    assert m3.encoder_name == cfg.model("m1_unet_r34").encoder_name


def test_classes_verified_in_phase2() -> None:
    """Hasil verifikasi Fase 2 (PRD §20 1.2): ID 0-9 mengikuti urutan README, warna = palet resmi."""
    cfg = load_config()
    cfg.classes.require_verified()
    assert [c.id for c in cfg.classes.ordered()] == list(range(10))
    assert cfg.classes.names == tuple(TEST_NAMES)
    assert [c.color for c in cfg.classes.ordered()] == TEST_COLORS
    assert cfg.classes.ids_in_group("flooded") == (1, 3)
    assert cfg.classes.verification_note


def test_unverified_classes_block_use(config_copy: Path) -> None:
    """Aturan keras #3: ID kelas belum boleh dipakai sebelum diverifikasi dari data."""
    unverify_classes(config_copy)
    cfg = load_config(config_copy)
    with pytest.raises(ConfigError, match="belum diverifikasi"):
        cfg.classes.require_verified()
    assert cfg.classes.names[0] == "Background"
    assert cfg.classes.names[-1] == "Grass"


def test_paths_are_absolute() -> None:
    cfg = load_config()
    assert cfg.base.paths.raw_root.is_absolute()
    assert cfg.base.paths.raw_root == (cfg.root / "data/FloodNet/FloodNet-Supervised_v1.0").resolve()


def test_unknown_key_rejected(config_copy: Path) -> None:
    raw = read_yaml(config_copy / "base.yaml")
    raw["train"]["batch_sise"] = 8  # salah ketik
    write_yaml(config_copy / "base.yaml", raw)
    with pytest.raises(ConfigError, match="kunci tidak dikenal"):
        load_config(config_copy)


def test_missing_key_rejected(config_copy: Path) -> None:
    raw = read_yaml(config_copy / "base.yaml")
    del raw["train"]["max_epochs"]
    write_yaml(config_copy / "base.yaml", raw)
    with pytest.raises(ConfigError, match="kunci wajib hilang"):
        load_config(config_copy)


def test_wrong_type_rejected(config_copy: Path) -> None:
    raw = read_yaml(config_copy / "base.yaml")
    raw["train"]["batch_size"] = "4"
    write_yaml(config_copy / "base.yaml", raw)
    with pytest.raises(ConfigError, match="bilangan bulat"):
        load_config(config_copy)


def test_bool_is_not_int(config_copy: Path) -> None:
    raw = read_yaml(config_copy / "base.yaml")
    raw["train"]["max_epochs"] = True
    write_yaml(config_copy / "base.yaml", raw)
    with pytest.raises(ConfigError, match="bilangan bulat"):
        load_config(config_copy)


def test_comparison_with_unknown_model_rejected(config_copy: Path) -> None:
    raw = read_yaml(config_copy / "base.yaml")
    raw["stats"]["comparisons"][0] = ["m1_unet_r34", "m9_tidak_ada"]
    write_yaml(config_copy / "base.yaml", raw)
    with pytest.raises(ConfigError, match="m9_tidak_ada"):
        load_config(config_copy)


def test_model_name_must_match_filename(config_copy: Path) -> None:
    path = config_copy / "models" / "m1_unet_r34.yaml"
    raw = read_yaml(path)
    raw["name"] = "nama_lain"
    write_yaml(path, raw)
    with pytest.raises(ConfigError, match="nama berkas"):
        load_config(config_copy)


def _verify_classes(config_copy: Path, ids: list[int]) -> None:
    path = config_copy / "classes.yaml"
    raw = read_yaml(path)
    raw["verified"] = True
    raw["verification_note"] = "tes"
    for cls, class_id in zip(raw["classes"], ids):
        cls["id"] = class_id
        cls["color"] = [0, 0, 0]
    write_yaml(path, raw)


def test_verified_classes_accepted(config_copy: Path) -> None:
    _verify_classes(config_copy, list(range(10)))
    cfg = load_config(config_copy)
    cfg.classes.require_verified()
    assert cfg.classes.ids_in_group("flooded") == (1, 3)


def test_verified_requires_note(config_copy: Path) -> None:
    _verify_classes(config_copy, list(range(10)))
    raw = read_yaml(config_copy / "classes.yaml")
    raw["verification_note"] = None
    write_yaml(config_copy / "classes.yaml", raw)
    with pytest.raises(ConfigError, match="verification_note"):
        load_config(config_copy)


def test_verified_duplicate_ids_rejected(config_copy: Path) -> None:
    _verify_classes(config_copy, [0, 1, 2, 3, 4, 5, 6, 7, 8, 8])
    with pytest.raises(ConfigError, match="duplikat"):
        load_config(config_copy)


def test_verified_id_equal_to_ignore_index_rejected(config_copy: Path) -> None:
    _verify_classes(config_copy, [0, 1, 2, 3, 4, 5, 6, 7, 8, 255])
    with pytest.raises(ConfigError, match="ignore_index"):
        load_config(config_copy)


def test_config_hash_tracks_content_not_comments(config_copy: Path) -> None:
    original = load_config(config_copy).config_hash
    path = config_copy / "base.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "\n# komentar baru\n", encoding="utf-8")
    assert load_config(config_copy).config_hash == original

    raw = read_yaml(path)
    raw["train"]["max_epochs"] = 50
    write_yaml(path, raw)
    assert load_config(config_copy).config_hash != original
