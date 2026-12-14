"""Perintah ``floodnet cache``: perkecil foto & mask sekali ke ukuran cache (PRD §5.4, K6).

Foto 4000x3000 (12 juta piksel) terlalu berat dibaca ulang setiap epoch. Cache
menyimpan versi 1024x768 (rasio 4:3 tetap):

- foto  : rotasi EXIF diterapkan (lihat ``data/imageio.py``), lalu interpolasi
  ``area`` (rata-rata piksel; terbaik untuk memperkecil),
- mask  : interpolasi ``nearest`` (ambil satu piksel terdekat; label tetap
  bilangan bulat, tidak ada "kelas 4,5" hasil campuran).

Struktur: ``<cache_root>/<split>/images/<stem>.png`` dan ``.../masks/<stem>.png``.
Penulisan atomik (berkas sementara lalu ganti nama) sehingga proses yang
terputus bisa dijalankan ulang tanpa berkas setengah jadi.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.imageio import read_mask, read_rgb_oriented
from floodnet_seg.data.splits import read_split_list, split_list_hash
from floodnet_seg.utils.parallel import limit_child_blas_threads

MANIFEST_NAME = "manifest.json"
MASK_EXT = ".png"  # mask selalu PNG: lossless, label tidak boleh berubah
INTERPOLATIONS: dict[str, int] = {
    "area": cv2.INTER_AREA,
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
}
_UINT8_VALUES = np.iinfo(np.uint8).max + 1


class CacheError(RuntimeError):
    """Cache tidak bisa dibuat atau tidak cocok dengan konfigurasi."""


@dataclass(frozen=True)
class CacheJob:
    split: str
    stem: str
    src_image: Path
    src_mask: Path
    dst_image: Path
    dst_mask: Path
    width: int
    height: int
    image_interpolation: int
    mask_interpolation: int
    png_compression: int


@dataclass(frozen=True)
class CacheItem:
    split: str
    stem: str
    written: bool                  # False = sudah ada dari run sebelumnya
    value_counts: dict[int, int]   # nilai piksel mask cache -> jumlah


@dataclass(frozen=True)
class CacheResult:
    counts: dict[str, tuple[int, int]]   # split -> (total, baru ditulis)
    manifest_path: Path


def cache_paths(cache_root: Path, split: str, stem: str, image_ext: str) -> tuple[Path, Path]:
    """Lokasi foto dan mask cache untuk satu stem."""
    return cache_root / split / "images" / f"{stem}{image_ext}", cache_root / split / "masks" / f"{stem}{MASK_EXT}"


def _png_params(path: Path, compression: int) -> list[int]:
    return [cv2.IMWRITE_PNG_COMPRESSION, compression] if path.suffix.lower() == ".png" else []


def _atomic_imwrite(path: Path, array: np.ndarray, params: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")  # akhiran tetap agar OpenCV tahu formatnya
    if not cv2.imwrite(str(tmp), array, params):
        raise CacheError(f"Gagal menulis {tmp}")
    os.replace(tmp, path)


def cache_one(job: CacheJob) -> CacheItem:
    """Buat (atau periksa) cache satu pasangan foto-mask."""
    cv2.setNumThreads(1)
    expected_shape = (job.height, job.width)
    if job.dst_image.is_file() and job.dst_mask.is_file():
        with Image.open(job.dst_image) as img:
            image_ok = img.size == (job.width, job.height)
        mask = cv2.imread(str(job.dst_mask), cv2.IMREAD_UNCHANGED)
        if not image_ok or mask is None or mask.shape != expected_shape:
            raise CacheError(f"Berkas cache {job.split}/{job.stem} rusak atau ukurannya salah; hapus lalu ulangi.")
        written = False
    else:
        # Rotasi EXIF diterapkan: pada FloodNet mask sejajar dengan foto SETELAH rotasi (temuan Fase 2).
        try:
            image = cv2.cvtColor(read_rgb_oriented(job.src_image), cv2.COLOR_RGB2BGR)
            mask = read_mask(job.src_mask)
        except OSError as exc:
            raise CacheError(f"Gagal membaca {job.split}/{job.stem}: {exc}") from exc
        if image.shape[:2] != mask.shape:
            raise CacheError(f"{job.split}/{job.stem}: ukuran foto {image.shape[:2]} != mask {mask.shape}")
        size = (job.width, job.height)  # OpenCV memakai (lebar, tinggi)
        image = cv2.resize(image, size, interpolation=job.image_interpolation)
        mask = cv2.resize(mask, size, interpolation=job.mask_interpolation)
        _atomic_imwrite(job.dst_image, image, _png_params(job.dst_image, job.png_compression))
        _atomic_imwrite(job.dst_mask, mask, _png_params(job.dst_mask, job.png_compression))
        written = True
    counts = np.bincount(mask.ravel(), minlength=_UINT8_VALUES)
    return CacheItem(job.split, job.stem, written, {int(v): int(c) for v, c in enumerate(counts) if c})


def _cache_params(cfg: ProjectConfig) -> dict[str, object]:
    pp = cfg.base.preprocess
    splits_dir = cfg.base.paths.splits_dir
    return {
        "width": pp.cache_width,
        "height": pp.cache_height,
        "image_interpolation": pp.image_interpolation,
        "mask_interpolation": pp.mask_interpolation,
        "image_ext": pp.cache_image_ext,
        "png_compression": pp.cache_png_compression,
        "split_list_sha256": {s: split_list_hash(splits_dir, s) for s in cfg.base.dataset.splits},
    }


def read_manifest(cache_root: Path) -> dict[str, object] | None:
    path = cache_root / MANIFEST_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def require_cache(cfg: ProjectConfig) -> None:
    """Pastikan cache lengkap dan dibuat dengan pengaturan serta daftar split yang sekarang.

    Raises:
        CacheError: cache belum ada, belum selesai, atau tidak cocok dengan konfigurasi.
    """
    manifest = read_manifest(cfg.base.paths.cache_root)
    if manifest is None or manifest.get("status") != "complete":
        raise CacheError(f"Cache di {cfg.base.paths.cache_root} belum lengkap. Jalankan `floodnet cache`.")
    if manifest.get("params") != _cache_params(cfg):
        raise CacheError("Cache dibuat dengan pengaturan/daftar split berbeda dari konfigurasi sekarang. "
                         "Hapus folder cache lalu jalankan `floodnet cache`.")


def _write_manifest(cache_root: Path, manifest: dict[str, object]) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    path = cache_root / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_cache(cfg: ProjectConfig, num_workers: int | None = None, progress: bool = True) -> CacheResult:
    """Buat cache untuk semua pasangan valid di daftar split.

    Raises:
        ConfigError: ID kelas belum diverifikasi.
        CacheError: cache lama dibuat dengan pengaturan berbeda, berkas gagal dibaca/ditulis,
            atau mask cache memuat nilai di luar ID kelas.
    """
    cfg.classes.require_verified()
    pp, paths = cfg.base.preprocess, cfg.base.paths
    for name in (pp.image_interpolation, pp.mask_interpolation):
        if name not in INTERPOLATIONS:
            raise CacheError(f"Interpolasi '{name}' tidak dikenal. Pilihan: {sorted(INTERPOLATIONS)}")
    cache_root = paths.cache_root
    params = _cache_params(cfg)
    old = read_manifest(cache_root)
    if old is not None and old.get("params") != params:
        raise CacheError(
            f"Cache di {cache_root} dibuat dengan pengaturan/daftar split berbeda. "
            "Hapus folder itu lalu jalankan ulang `floodnet cache`."
        )
    _write_manifest(cache_root, {"status": "in_progress", "params": params})

    jobs: list[CacheJob] = []
    for split in cfg.base.dataset.splits:
        for entry in read_split_list(paths.splits_dir, split):
            dst_image, dst_mask = cache_paths(cache_root, split, entry.stem, pp.cache_image_ext)
            jobs.append(CacheJob(
                split=split, stem=entry.stem,
                src_image=paths.raw_root / entry.image, src_mask=paths.raw_root / entry.mask,
                dst_image=dst_image, dst_mask=dst_mask,
                width=pp.cache_width, height=pp.cache_height,
                image_interpolation=INTERPOLATIONS[pp.image_interpolation],
                mask_interpolation=INTERPOLATIONS[pp.mask_interpolation],
                png_compression=pp.cache_png_compression,
            ))

    workers = pp.cache_num_workers if num_workers is None else num_workers

    def run(iterator: Iterable[CacheItem]) -> list[CacheItem]:
        return list(tqdm(iterator, total=len(jobs), disable=not progress, desc="Cache", unit="pasang"))

    if workers <= 1:
        items = run(map(cache_one, jobs))
    else:
        limit_child_blas_threads()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            items = run(pool.map(cache_one, jobs))

    known = {int(c.id) for c in cfg.classes.classes}  # type: ignore[arg-type]
    foreign = sorted({v for item in items for v in item.value_counts if v not in known})
    if foreign:
        raise CacheError(f"Mask cache memuat nilai di luar ID kelas: {foreign}")

    counts: dict[str, tuple[int, int]] = {}
    pixels: dict[str, dict[str, int]] = {}
    for split in cfg.base.dataset.splits:
        in_split = [i for i in items if i.split == split]
        counts[split] = (len(in_split), sum(i.written for i in in_split))
        pixels[split] = {str(cid): sum(i.value_counts.get(cid, 0) for i in in_split) for cid in sorted(known)}

    manifest_path = _write_manifest(cache_root, {
        "status": "complete",
        "params": params,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash,
        "counts": {s: n for s, (n, _) in counts.items()},
        "class_pixel_counts": pixels,
    })
    return CacheResult(counts=counts, manifest_path=manifest_path)
