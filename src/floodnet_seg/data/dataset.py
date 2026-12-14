"""Dataset yang membaca cache 1024x768 (PRD §5.4, §5.5). Modul ini SENGAJA tidak mengimpor PyTorch.

Alasannya praktis (temuan F3 di Windows): setiap proses pemuat data yang mengimpor
PyTorch memesan ±1,5 GB memori virtual untuk DLL CUDA. Dengan beberapa proses, batas
memori virtual laptop terlampaui dan training gagal. Proses pemuat cukup membaca PNG
dan mengolah array NumPy; konversi ke tensor dilakukan di proses utama (``loader.py``).

Keacakan augmentasi dapat diulang dan tahan lanjut-run: ``EpochSampler`` memberi
pasangan ``(epoch, indeks)``, lalu dataset membuat pembangkit acak dari
``(seed, epoch, indeks)``. Foto ke-i di epoch ke-e selalu mendapat augmentasi yang
sama, berapa pun jumlah proses pemuat dan walau training sempat terputus.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.cache import cache_paths, require_cache
from floodnet_seg.data.splits import read_split_list
from floodnet_seg.data.transforms import EvalTransform, TrainTransform

Key = int | tuple[int, int]
Item = tuple[np.ndarray, np.ndarray, int]


class EpochSampler:
    """Urutan acak per epoch yang ditentukan oleh (seed, epoch); menghasilkan (epoch, indeks)."""

    def __init__(self, n_items: int, seed: int) -> None:
        self.n_items = n_items
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[tuple[int, int]]:
        order = np.random.default_rng([self.seed, self.epoch]).permutation(self.n_items)
        return iter((self.epoch, int(i)) for i in order)

    def __len__(self) -> int:
        return self.n_items


class FloodNetDataset:
    """Pasangan foto-mask dari cache untuk satu split.

    ``dataset[key]`` menerima indeks biasa (validasi/test) atau ``(epoch, indeks)`` (latih) dan
    mengembalikan (foto float32 3xHxW, mask int64 HxW, indeks).
    """

    def __init__(self, cache_root: Path, split: str, stems: list[str], image_ext: str,
                 transform: TrainTransform | EvalTransform, seed: int = 0) -> None:
        self.cache_root = cache_root
        self.split = split
        self.stems = stems
        self.image_ext = image_ext
        self.transform = transform
        self.seed = seed

    def __len__(self) -> int:
        return len(self.stems)

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Foto RGB uint8 dan mask uint8 dari cache."""
        image_path, mask_path = cache_paths(self.cache_root, self.split, self.stems[index], self.image_ext)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None:
            raise FileNotFoundError(f"Berkas cache hilang/rusak: {image_path} atau {mask_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask

    def __getitem__(self, key: Key) -> Item:
        if isinstance(key, tuple):
            epoch, index = key
            image, mask = self.read(index)
            x, y = self.transform(image, mask, np.random.default_rng([self.seed, epoch, index]))
        else:
            index = key
            image, mask = self.read(index)
            x, y = self.transform(image, mask)  # type: ignore[call-arg]
        return x, y, index


def make_dataset(cfg: ProjectConfig, split: str, transform: TrainTransform | EvalTransform,
                 seed: int = 0) -> FloodNetDataset:
    """Dataset untuk ``split`` dari daftar split resmi (hasil `floodnet check`) dan cache."""
    require_cache(cfg)
    stems = [entry.stem for entry in read_split_list(cfg.base.paths.splits_dir, split)]
    return FloodNetDataset(cfg.base.paths.cache_root, split, stems, cfg.base.preprocess.cache_image_ext,
                           transform, seed)
