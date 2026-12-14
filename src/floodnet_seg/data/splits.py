"""Daftar file per split + hash SHA-256 (PRD §5.5, §10).

``floodnet check`` menulis ``results/splits/<split>.csv`` berisi pasangan
foto-mask yang lolos pemeriksaan. Semua tahap berikutnya (cache, training,
evaluasi) hanya memakai daftar ini, dan hash berkas daftar dicatat di setiap run
agar ketahuan bila data berubah.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

SPLIT_COLUMNS = ("stem", "image", "mask", "image_sha256", "mask_sha256")
_HASH_CHUNK_BYTES = 1 << 20  # baca berkas per 1 MiB saat menghitung hash


@dataclass(frozen=True)
class SplitEntry:
    """Satu pasangan foto-mask yang valid. Path relatif terhadap ``paths.raw_root``."""

    stem: str
    image: str
    mask: str
    image_sha256: str
    mask_sha256: str


def stem_sort_key(stem: str) -> tuple[int, int, str]:
    """Urutkan '6336' sebelum '10165' (angka), lalu nama non-angka secara abjad."""
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def sha256_file(path: Path) -> str:
    """Hash SHA-256 isi berkas (heksadesimal)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_list_path(splits_dir: Path, split: str) -> Path:
    return splits_dir / f"{split}.csv"


def write_split_list(splits_dir: Path, split: str, entries: list[SplitEntry]) -> Path:
    """Tulis daftar split, terurut menurut stem, dengan akhir baris LF (hash sama di semua OS)."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = split_list_path(splits_dir, split)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(SPLIT_COLUMNS)
        for e in sorted(entries, key=lambda e: stem_sort_key(e.stem)):
            writer.writerow([e.stem, e.image, e.mask, e.image_sha256, e.mask_sha256])
    return path


def read_split_list(splits_dir: Path, split: str) -> list[SplitEntry]:
    """Baca daftar split yang ditulis ``floodnet check``."""
    path = split_list_path(splits_dir, split)
    if not path.is_file():
        raise FileNotFoundError(f"Daftar split '{split}' belum ada ({path}). Jalankan `floodnet check` dulu.")
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
            raise ValueError(f"{path.name}: kolom harus {SPLIT_COLUMNS}, ternyata {reader.fieldnames}")
        return [SplitEntry(**row) for row in reader]


def split_list_hash(splits_dir: Path, split: str) -> str:
    """Hash SHA-256 berkas daftar split (dicatat di run_info.json)."""
    return sha256_file(split_list_path(splits_dir, split))
