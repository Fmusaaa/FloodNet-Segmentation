"""Tes augmentasi (PRD §11.1 `test_transforms`): foto & mask berubah sinkron, label tetap ID bulat,
padding = ignore_index, dan hasil bisa diulang dengan seed yang sama."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from floodnet_seg.config import load_config
from floodnet_seg.data.dataset import EpochSampler
from floodnet_seg.data.transforms import EvalTransform, Normalizer, TrainTransform
from floodnet_seg.utils.synthetic import colorize, random_label
from tests.conftest import TEST_COLORS

IGNORE = 255
CROP = 64
COLORS = dict(enumerate(TEST_COLORS))


def _pair(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    label = random_label(rng, 96, 128, list(range(10)))
    return colorize(label, COLORS), label


def _transform(**changes: object) -> TrainTransform:
    cfg = load_config()
    aug = dataclasses.replace(cfg.base.augment, **changes)
    pp = cfg.base.preprocess
    return TrainTransform(aug, CROP, IGNORE, Normalizer(pp.normalize_mean, pp.normalize_std))


@pytest.mark.parametrize("seed", range(12))
def test_geometry_keeps_image_and_mask_in_sync(seed: int) -> None:
    """Foto = warna kelas dari mask; setelah augmentasi geometri, warna tiap piksel tetap = warna labelnya.

    Foto diperbesar/diperkecil dengan *nearest* di tes ini agar tepi objek tidak tercampur
    (interpolasi linear mencampur warna di tepi), sehingga kecocokan harus 100%.
    """
    image, label = _pair(seed)
    out_img, out_mask = _transform(scale_interpolation="nearest").geometric(image, label, np.random.default_rng(seed))
    assert out_img.shape == (CROP, CROP, 3) and out_mask.shape == (CROP, CROP)
    valid = out_mask != IGNORE
    lut = np.array(TEST_COLORS, dtype=np.uint8)
    np.testing.assert_array_equal(out_img[valid], lut[out_mask[valid]])
    assert set(np.unique(out_mask)) <= set(range(10)) | {IGNORE}


def test_linear_scaling_only_blends_object_edges() -> None:
    """Dengan interpolasi linear (bawaan), sebagian besar piksel tetap tepat; selisih hanya di tepi."""
    image, label = _pair(3)
    out_img, out_mask = _transform(scale_min=1.0, scale_max=1.0).geometric(image, label, np.random.default_rng(3))
    valid = out_mask != IGNORE
    lut = np.array(TEST_COLORS, dtype=np.uint8)
    assert (out_img[valid] == lut[out_mask[valid]]).all(axis=1).mean() > 0.95


def test_padding_gets_ignore_index() -> None:
    """Skala 0,4 membuat citra 51x38 < crop 64 -> harus diberi tepi berlabel ignore."""
    image, label = _pair()
    out_img, out_mask = _transform(scale_min=0.4, scale_max=0.4).geometric(image, label, np.random.default_rng(1))
    pad = out_mask == IGNORE
    assert pad.any()
    assert (out_img[pad] == 0).all()
    assert (out_mask == IGNORE).sum() == CROP * CROP - round(128 * 0.4) * round(96 * 0.4)


def test_full_transform_types_and_determinism() -> None:
    image, label = _pair()
    t = _transform()
    x1, y1 = t(image, label, np.random.default_rng([42, 3, 7]))
    x2, y2 = t(image, label, np.random.default_rng([42, 3, 7]))
    x3, _ = t(image, label, np.random.default_rng([42, 4, 7]))
    assert x1.dtype == np.float32 and x1.shape == (3, CROP, CROP)
    assert y1.dtype == np.int64 and y1.shape == (CROP, CROP)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(x1, x3)


def test_color_jitter_does_not_touch_mask() -> None:
    """Dengan geometri dimatikan, hanya foto yang berubah; mask identik."""
    image, label = _pair()
    t = _transform(scale_min=1.0, scale_max=1.0, hflip_p=0.0, vflip_p=0.0, rot90_p=0.0, gaussian_blur_p=1.0)
    rng_geo = np.random.default_rng(5)
    _, mask_geo = t.geometric(image, label, rng_geo)
    x, y = t(image, label, np.random.default_rng(5))
    np.testing.assert_array_equal(y, mask_geo)
    assert np.isfinite(x).all()


def test_eval_transform_normalizes_imagenet_mean_to_zero() -> None:
    cfg = load_config()
    pp = cfg.base.preprocess
    mean_rgb = np.round(np.array(pp.normalize_mean) * 255).astype(np.uint8)
    image = np.broadcast_to(mean_rgb, (4, 4, 3)).copy()
    x, y = EvalTransform(Normalizer(pp.normalize_mean, pp.normalize_std))(image, np.zeros((4, 4), np.uint8))
    assert np.abs(x).max() < 0.01
    assert y.dtype == np.int64


def test_epoch_sampler_is_deterministic_per_epoch() -> None:
    sampler = EpochSampler(10, seed=42)
    sampler.set_epoch(1)
    first = list(sampler)
    sampler.set_epoch(2)
    second = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) == first
    assert sorted(i for _, i in first) == list(range(10))
    assert [i for _, i in first] != [i for _, i in second]
    assert all(e == 2 for e, _ in second)
