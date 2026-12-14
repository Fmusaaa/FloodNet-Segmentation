"""Membaca foto & mask dengan aturan orientasi yang sama di seluruh proyek.

Temuan Fase 2 (results/data/RINGKASAN_DATA.md, PRD §20): 57 foto FloodNet
bertag EXIF ``Orientation = 3`` (putar 180 derajat), dan mask-nya sejajar dengan
foto SETELAH rotasi EXIF diterapkan. Karena itu semua pembacaan foto proyek ini
memakai ``read_rgb_oriented``. Mask PNG tidak punya tag EXIF, jadi dibaca apa adanya.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

# Nilai EXIF Orientation yang menukar lebar dan tinggi (rotasi 90/270 derajat).
_SWAPS_AXES = {5, 6, 7, 8}


def oriented_size(size: tuple[int, int], orientation: int | None) -> tuple[int, int]:
    """Ukuran (lebar, tinggi) foto setelah rotasi EXIF diterapkan."""
    width, height = size
    return (height, width) if orientation in _SWAPS_AXES else (width, height)


def exif_orientation(img: Image.Image) -> int | None:
    """Nilai tag EXIF Orientation (1 = normal, 3 = 180 derajat, ...), atau None bila tidak ada."""
    return img.getexif().get(ExifTags.Base.Orientation)


def read_rgb_oriented(path: Path) -> np.ndarray:
    """Baca foto sebagai array RGB uint8 (tinggi, lebar, 3) dengan rotasi EXIF diterapkan."""
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def read_mask(path: Path) -> np.ndarray:
    """Baca mask label sebagai array uint8 (tinggi, lebar). Gagal -> OSError."""
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise OSError(f"Mask tidak terbaca: {path}")
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise OSError(f"Mask bukan grayscale 8-bit: {path} (shape {mask.shape}, dtype {mask.dtype})")
    return mask
