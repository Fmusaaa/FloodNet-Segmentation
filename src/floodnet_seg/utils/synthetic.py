"""Data sintetis berstruktur FloodNet untuk pytest dan smoke test (PRD §11.1).

Membuat folder yang sama persis dengan dataset asli (foto JPEG, mask label PNG,
mask berwarna persegi, dan palet xlsx) tetapi berukuran kecil, sehingga seluruh
alur bisa diuji dalam hitungan detik tanpa data asli.

Setiap foto = warna kelas + derau, jadi model pada smoke test bisa belajar sesuatu.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from PIL import Image

from floodnet_seg.config import BaseConfig

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class SyntheticSpec:
    counts: dict[str, int]          # banyaknya foto per split
    width: int
    height: int
    color_mask_size: int            # mask berwarna resmi berbentuk persegi
    class_names: dict[int, str]     # ID -> nama kelas
    class_colors: dict[int, RGB]    # ID -> warna
    seed: int
    noise_std: float                # simpangan baku derau pada foto (0-255)
    jpeg_quality: int


def palette_label(name: str) -> str:
    """'Building Non-Flooded' -> 'building-non-flooded' (gaya penulisan palet resmi)."""
    return "-".join(name.lower().split())


def write_palette_xlsx(path: Path, entries: list[tuple[str, RGB]]) -> None:
    """Tulis palet seperti berkas resmi: nama di kolom G, '(R, G, B)' di kolom H."""
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    name_col, rgb_col = 7, 8
    for row, (name, (r, g, b)) in enumerate(entries, start=1):
        sheet.cell(row=row, column=name_col, value=name)
        sheet.cell(row=row, column=rgb_col, value=f"({r}, {g}, {b})")
    workbook.save(path)


def random_label(rng: np.random.Generator, height: int, width: int, class_ids: list[int]) -> np.ndarray:
    """Mask acak: latar satu kelas, lalu satu persegi panjang per kelas di posisi acak."""
    label = np.full((height, width), rng.choice(class_ids), dtype=np.uint8)
    for class_id in rng.permutation(class_ids):
        h = int(rng.integers(max(1, height // 6), max(2, height // 2)))
        w = int(rng.integers(max(1, width // 6), max(2, width // 2)))
        y = int(rng.integers(0, height - h + 1))
        x = int(rng.integers(0, width - w + 1))
        label[y:y + h, x:x + w] = class_id
    return label


def colorize(label: np.ndarray, colors: dict[int, RGB]) -> np.ndarray:
    """Mask label -> gambar RGB berwarna kelas."""
    lut = np.zeros((np.iinfo(np.uint8).max + 1, 3), dtype=np.uint8)
    for class_id, rgb in colors.items():
        lut[class_id] = rgb
    return lut[label]


def make_synthetic_floodnet(base: BaseConfig, spec: SyntheticSpec) -> dict[str, list[str]]:
    """Tulis dataset sintetis ke lokasi di ``base.paths``.

    Returns:
        stem per split (stem unik di seluruh split, berupa angka seperti data asli).
    """
    rng = np.random.default_rng(spec.seed)
    ds, paths = base.dataset, base.paths
    class_ids = sorted(spec.class_names)
    stems: dict[str, list[str]] = {}
    next_stem = 1
    for split in ds.splits:
        image_dir = paths.raw_root / ds.image_dir_for(split)
        mask_dir = paths.raw_root / ds.mask_dir_for(split)
        color_dir = paths.color_masks_root / ds.color_mask_dirs[split]
        for folder in (image_dir, mask_dir, color_dir):
            folder.mkdir(parents=True, exist_ok=True)
        stems[split] = []
        for _ in range(spec.counts[split]):
            stem = str(next_stem)
            next_stem += 1
            label = random_label(rng, spec.height, spec.width, class_ids)
            rgb = colorize(label, spec.class_colors).astype(np.float32)
            rgb += rng.normal(0.0, spec.noise_std, size=rgb.shape)
            image = np.clip(rgb, 0, np.iinfo(np.uint8).max).astype(np.uint8)
            Image.fromarray(image).save(image_dir / f"{stem}{ds.image_suffix}", quality=spec.jpeg_quality)
            cv2.imwrite(str(mask_dir / f"{stem}{ds.mask_suffix}"), label)
            square = cv2.resize(label, (spec.color_mask_size, spec.color_mask_size),
                                interpolation=cv2.INTER_NEAREST)
            color = colorize(square, spec.class_colors)
            cv2.imwrite(str(color_dir / f"{stem}{ds.mask_suffix}"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
            stems[split].append(stem)
    write_palette_xlsx(paths.color_palette_xlsx,
                       [(palette_label(spec.class_names[i]), spec.class_colors[i]) for i in class_ids])
    return stems
