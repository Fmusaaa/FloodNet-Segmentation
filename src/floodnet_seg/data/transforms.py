"""Augmentasi data latih dan normalisasi (PRD §5.4, §7.2).

Prinsip: setiap perubahan GEOMETRI (skala, potong, balik, putar) diterapkan sama
persis ke foto dan mask, agar label tetap menempel pada objeknya. Perubahan WARNA
(kecerahan, kontras, saturasi, hue, blur) hanya untuk foto.

Mask selalu diubah dengan "nearest" (tanpa rata-rata), sehingga isinya tetap ID
kelas bulat. Daerah tambahan (padding) diberi label ``ignore_index``.

Keacakan berasal dari ``numpy.random.Generator`` yang diberikan pemanggil, jadi
hasil augmentasi bisa diulang persis bila seed-nya sama.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from floodnet_seg.config import AugmentConfig, ConfigError

INTERPOLATIONS: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
}
_MAX_UINT8 = float(np.iinfo(np.uint8).max)
_FULL_TURN_DEGREES = 360.0
_ROT90_CHOICES = (1, 2, 3)   # putar 90, 180, atau 270 derajat


@dataclass(frozen=True)
class Normalizer:
    """Foto RGB uint8 (H, W, 3) -> tensor-siap float32 (3, H, W) dengan rerata/sd ImageNet."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        x = image.astype(np.float32) / _MAX_UINT8 if image.dtype == np.uint8 else image.astype(np.float32)
        x = (x - np.asarray(self.mean, np.float32)) / np.asarray(self.std, np.float32)
        return np.ascontiguousarray(x.transpose(2, 0, 1))


def random_scale(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, scale_min: float,
                 scale_max: float, interpolation: int) -> tuple[np.ndarray, np.ndarray]:
    scale = rng.uniform(scale_min, scale_max)
    height, width = mask.shape
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return (cv2.resize(image, size, interpolation=interpolation),
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))


def pad_to(image: np.ndarray, mask: np.ndarray, size: int, ignore_index: int,
           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Tambah tepi bila lebih kecil dari ``size``; posisi gambar di dalam bingkai diacak."""
    height, width = mask.shape
    pad_h, pad_w = max(0, size - height), max(0, size - width)
    if pad_h == 0 and pad_w == 0:
        return image, mask
    top, left = int(rng.integers(0, pad_h + 1)), int(rng.integers(0, pad_w + 1))
    border = (top, pad_h - top, left, pad_w - left)
    image = cv2.copyMakeBorder(image, *border, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    mask = cv2.copyMakeBorder(mask, *border, cv2.BORDER_CONSTANT, value=ignore_index)
    return image, mask


def random_crop(image: np.ndarray, mask: np.ndarray, size: int,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    height, width = mask.shape
    y = int(rng.integers(0, height - size + 1))
    x = int(rng.integers(0, width - size + 1))
    return image[y:y + size, x:x + size], mask[y:y + size, x:x + size]


def color_jitter(image: np.ndarray, rng: np.random.Generator, brightness: float, contrast: float,
                 saturation: float, hue_degrees: float) -> np.ndarray:
    """Ubah kecerahan, kontras, saturasi (faktor acak 1 +- nilai) dan geser hue (+- derajat).

    Masukan & keluaran: float32 dalam rentang 0-1.
    """
    x = image * rng.uniform(1 - brightness, 1 + brightness)
    gray_mean = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2GRAY).mean()
    x = (x - gray_mean) * rng.uniform(1 - contrast, 1 + contrast) + gray_mean
    gray = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2GRAY)[..., None]
    x = (x - gray) * rng.uniform(1 - saturation, 1 + saturation) + gray
    x = np.clip(x, 0, 1).astype(np.float32)
    shift = rng.uniform(-hue_degrees, hue_degrees)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)  # float32: H dalam derajat 0-360
    hsv[..., 0] = (hsv[..., 0] + shift) % _FULL_TURN_DEGREES
    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0, 1)


class TrainTransform:
    """Augmentasi latih lengkap (PRD §7.2): skala -> pad -> crop -> flip -> rot90 -> warna -> blur -> normalisasi."""

    def __init__(self, augment: AugmentConfig, crop_size: int, ignore_index: int, normalizer: Normalizer) -> None:
        if augment.scale_interpolation not in INTERPOLATIONS:
            raise ConfigError(f"augment.scale_interpolation '{augment.scale_interpolation}' tidak dikenal")
        self.aug = augment
        self.crop_size = crop_size
        self.ignore_index = ignore_index
        self.normalizer = normalizer
        self.interpolation = INTERPOLATIONS[augment.scale_interpolation]

    def geometric(self, image: np.ndarray, mask: np.ndarray,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Bagian geometri saja (dipakai juga oleh tes sinkronisasi foto-mask)."""
        aug = self.aug
        image, mask = random_scale(image, mask, rng, aug.scale_min, aug.scale_max, self.interpolation)
        image, mask = pad_to(image, mask, self.crop_size, self.ignore_index, rng)
        image, mask = random_crop(image, mask, self.crop_size, rng)
        if rng.random() < aug.hflip_p:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if rng.random() < aug.vflip_p:
            image, mask = image[::-1], mask[::-1]
        if rng.random() < aug.rot90_p:
            k = int(rng.choice(_ROT90_CHOICES))
            image, mask = np.rot90(image, k), np.rot90(mask, k)
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)

    def __call__(self, image: np.ndarray, mask: np.ndarray,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        aug = self.aug
        image, mask = self.geometric(image, mask, rng)
        x = image.astype(np.float32) / _MAX_UINT8
        x = color_jitter(x, rng, aug.brightness, aug.contrast, aug.saturation, aug.hue_degrees)
        if rng.random() < aug.gaussian_blur_p:
            sigma = rng.uniform(*aug.gaussian_blur_sigma)
            x = cv2.GaussianBlur(x, (0, 0), sigma)  # ukuran kernel dihitung OpenCV dari sigma
        return self.normalizer(x), mask.astype(np.int64)


class EvalTransform:
    """Validasi & test: citra utuh, tanpa augmentasi, hanya normalisasi (PRD §5.4)."""

    def __init__(self, normalizer: Normalizer) -> None:
        self.normalizer = normalizer

    def __call__(self, image: np.ndarray, mask: np.ndarray,
                 rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
        return self.normalizer(image), mask.astype(np.int64)
