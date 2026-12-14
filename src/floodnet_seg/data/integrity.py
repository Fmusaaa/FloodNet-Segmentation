"""Pemeriksaan integritas pasangan foto-mask FloodNet (PRD §5.3).

Alur:
1. ``discover_pairs`` mencocokkan foto ``<stem>.jpg`` dengan mask ``<stem>_lab.png``
   di setiap split (berdasarkan nama berkas).
2. ``inspect_pair`` memeriksa SATU pasangan: foto & mask terbaca, ukuran sama
   (setelah rotasi EXIF), nilai piksel mask, hash berkas, hash persepsi foto,
   pasangan (ID, warna) terhadap mask berwarna resmi, dan skor kesejajaran
   foto-mask. Fungsi ini berdiri sendiri agar bisa dijalankan paralel.
3. ``find_cross_split_duplicates`` dan ``aggregate_color_evidence`` merangkum
   hasil seluruh pasangan.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from floodnet_seg.config import BaseConfig
from floodnet_seg.data.imageio import exif_orientation, oriented_size, read_mask
from floodnet_seg.data.splits import sha256_file, stem_sort_key

STATUS_OK = "ok"
STATUS_EXCLUDED = "excluded"
EXIF_ORIENTATION_NORMAL = 1   # nilai tag EXIF "Orientation" untuk foto tanpa rotasi

_UINT8_VALUES = np.iinfo(np.uint8).max + 1   # banyaknya nilai yang mungkin pada mask 8-bit
_RGB_SHIFT = 24                              # ID kelas disimpan di atas 24 bit warna RGB
_RGB_MASK = (1 << _RGB_SHIFT) - 1
_HALF_TURN = 2                               # np.rot90(..., 2) = putar 180 derajat

RGB = tuple[int, int, int]


def unpack_rgb(value: int) -> RGB:
    """Bilangan 24-bit -> (R, G, B), mis. 0xFF0000 -> (255, 0, 0)."""
    return (value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF


class DataLayoutError(FileNotFoundError):
    """Folder dataset tidak sesuai struktur yang diharapkan di configs/base.yaml."""


@dataclass(frozen=True)
class PairJob:
    """Pekerjaan memeriksa satu foto (dengan atau tanpa mask)."""

    split: str
    stem: str
    image_path: Path | None
    mask_path: Path | None
    color_mask_path: Path | None
    phash_hash_size: int
    phash_reduce_factor: int
    alignment_probe_width: int


@dataclass
class PairRecord:
    """Hasil pemeriksaan satu pasangan foto-mask."""

    split: str
    stem: str
    image_path: Path | None
    mask_path: Path | None
    color_mask_path: Path | None
    reasons: list[str] = field(default_factory=list)       # alasan dikeluarkan
    stored_size: tuple[int, int] | None = None             # (lebar, tinggi) seperti tersimpan di berkas
    image_size: tuple[int, int] | None = None              # (lebar, tinggi) setelah rotasi EXIF
    mask_size: tuple[int, int] | None = None
    exif_orientation: int | None = None
    value_counts: dict[int, int] = field(default_factory=dict)            # nilai piksel -> jumlah
    color_pairs: dict[tuple[int, int], int] = field(default_factory=dict)  # (ID, RGB24) -> jumlah
    align_stored: float | None = None    # skor kesejajaran foto apa adanya (kecil = sejajar)
    align_rot180: float | None = None    # skor bila foto diputar 180 derajat
    image_sha256: str | None = None
    mask_sha256: str | None = None
    phash: str | None = None
    foreign_values: tuple[int, ...] = ()   # diisi setelah ID kelas terverifikasi

    @property
    def status(self) -> str:
        return STATUS_EXCLUDED if self.reasons else STATUS_OK


@dataclass(frozen=True)
class DuplicatePair:
    """Dua foto di split berbeda yang hash persepsinya (hampir) sama."""

    split_a: str
    stem_a: str
    split_b: str
    stem_b: str
    hamming: int        # jumlah bit berbeda pada hash persepsi (0 = identik secara visual)
    same_file: bool     # SHA-256 berkas sama persis


@dataclass(frozen=True)
class ColorEvidence:
    """Bukti warna untuk satu ID kelas, dari seluruh mask berwarna resmi.

    Setiap foto yang memuat ID ini "memilih" warna yang paling sering menutupi
    piksel ber-ID itu. ``dominant_rgb`` adalah pemenang suara.
    """

    class_id: int
    dominant_rgb: RGB
    vote_share: float          # porsi foto yang memilih dominant_rgb
    pixel_agreement: float     # porsi piksel ber-ID ini yang tampil dengan dominant_rgb
    n_images: int
    n_pixels: int
    votes: tuple[tuple[RGB, int], ...]   # (warna, jumlah foto), terurut menurun


# ---------------------------------------------------------------------------
# 1. Mencocokkan foto dengan mask
# ---------------------------------------------------------------------------


def discover_pairs(base: BaseConfig) -> tuple[list[PairJob], list[PairRecord]]:
    """Cocokkan foto dan mask per split berdasarkan nama berkas.

    Returns:
        (jobs, orphan_masks): ``jobs`` = satu pekerjaan per foto (mask bisa
        ``None`` bila tidak ada); ``orphan_masks`` = mask tanpa foto, langsung
        dicatat sebagai dikeluarkan.

    Raises:
        DataLayoutError: folder foto/mask suatu split tidak ditemukan.
    """
    ds, paths, chk = base.dataset, base.paths, base.check
    jobs: list[PairJob] = []
    orphans: list[PairRecord] = []
    for split in ds.splits:
        image_dir = paths.raw_root / ds.image_dir_for(split)
        mask_dir = paths.raw_root / ds.mask_dir_for(split)
        for folder in (image_dir, mask_dir):
            if not folder.is_dir():
                raise DataLayoutError(f"Folder tidak ditemukan: {folder} (cek paths.raw_root di configs/base.yaml)")
        color_dir = paths.color_masks_root / ds.color_mask_dirs[split]

        images = {p.name[: -len(ds.image_suffix)]: p for p in image_dir.glob(f"*{ds.image_suffix}")}
        masks = {p.name[: -len(ds.mask_suffix)]: p for p in mask_dir.glob(f"*{ds.mask_suffix}")}

        for stem in sorted(images, key=stem_sort_key):
            color_path = color_dir / f"{stem}{ds.mask_suffix}"
            jobs.append(PairJob(
                split=split,
                stem=stem,
                image_path=images[stem],
                mask_path=masks.get(stem),
                color_mask_path=color_path if color_path.is_file() else None,
                phash_hash_size=chk.phash_hash_size,
                phash_reduce_factor=chk.phash_reduce_factor,
                alignment_probe_width=chk.alignment_probe_width,
            ))
        for stem in sorted(set(masks) - set(images), key=stem_sort_key):
            orphans.append(PairRecord(split=split, stem=stem, image_path=None, mask_path=masks[stem],
                                      color_mask_path=None, reasons=["mask tanpa foto"]))
    return jobs, orphans


# ---------------------------------------------------------------------------
# 2. Memeriksa satu pasangan (dijalankan paralel)
# ---------------------------------------------------------------------------


def variance_ratio(photo: np.ndarray, label: np.ndarray) -> float | None:
    """Skor kesejajaran foto-mask: variasi warna DI DALAM kelas dibagi variasi total.

    Bila mask pas dengan foto, piksel satu kelas (mis. semua "rumput") warnanya
    mirip, sehingga rasio kecil. Bila mask bergeser/terbalik, tiap kelas berisi
    campuran benda sehingga rasio mendekati 1. ``None`` bila mask hanya satu kelas.
    """
    x = photo.reshape(-1, 3).astype(np.float64)
    y = label.ravel()
    counts = np.bincount(y, minlength=_UINT8_VALUES)
    present = counts > 0
    if present.sum() < 2:
        return None
    total = ((x - x.mean(axis=0)) ** 2).sum()
    if total == 0:
        return None
    sums = np.stack([np.bincount(y, weights=x[:, c], minlength=_UINT8_VALUES) for c in range(3)], axis=1)
    # Jumlah kuadrat dalam-kelas = sum(x^2) - sum_k |jumlah_k|^2 / n_k
    within = (x ** 2).sum() - ((sums[present] ** 2).sum(axis=1) / counts[present]).sum()
    return float(within / total)


def _inspect_image(job: PairJob, rec: PairRecord) -> np.ndarray | None:
    """Periksa foto; kembalikan versi kecil foto APA ADANYA (untuk skor kesejajaran)."""
    assert job.image_path is not None
    try:
        with Image.open(job.image_path) as img:
            img.load()  # dekode penuh: berkas terpotong/rusak akan gagal di sini
            rec.stored_size = img.size
            rec.exif_orientation = exif_orientation(img)
            rec.image_size = oriented_size(img.size, rec.exif_orientation)
            rgb = img.convert("RGB")
            oriented = ImageOps.exif_transpose(rgb) if rec.exif_orientation else rgb
            rec.phash = str(imagehash.phash(oriented.reduce(job.phash_reduce_factor),
                                            hash_size=job.phash_hash_size))
            probe_h = round(img.size[1] * job.alignment_probe_width / img.size[0])
            small = np.asarray(rgb.resize((job.alignment_probe_width, probe_h), Image.Resampling.BOX))
        rec.image_sha256 = sha256_file(job.image_path)
        return small
    except (OSError, ValueError, SyntaxError) as exc:
        rec.reasons.append(f"foto tidak terbaca ({exc})")
        return None


def _inspect_mask(job: PairJob, rec: PairRecord) -> np.ndarray | None:
    assert job.mask_path is not None
    try:
        mask = read_mask(job.mask_path)
    except OSError as exc:
        rec.reasons.append(str(exc).split(":")[0].lower())
        return None
    rec.mask_size = (mask.shape[1], mask.shape[0])
    counts = np.bincount(mask.ravel(), minlength=_UINT8_VALUES)
    rec.value_counts = {int(v): int(c) for v, c in enumerate(counts) if c}
    rec.mask_sha256 = sha256_file(job.mask_path)
    return mask


def _inspect_color_mask(job: PairJob, rec: PairRecord, mask: np.ndarray) -> None:
    """Hitung pasangan (ID dari mask label, warna dari mask berwarna) per piksel."""
    assert job.color_mask_path is not None
    color = cv2.imread(str(job.color_mask_path), cv2.IMREAD_COLOR)
    if color is None:
        return  # mask berwarna hanya untuk cek silang; gagal baca tidak mengeluarkan pasangan
    rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    # Mask berwarna resmi berukuran 1024x1024: perkecil mask label (nearest) ke ukuran itu.
    label = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    rgb24 = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    key = (label.astype(np.uint32) << _RGB_SHIFT) | rgb24
    keys, counts = np.unique(key, return_counts=True)
    rec.color_pairs = {(int(k >> _RGB_SHIFT), int(k & _RGB_MASK)): int(c) for k, c in zip(keys, counts)}


def _inspect_alignment(rec: PairRecord, photo_small: np.ndarray, mask: np.ndarray) -> None:
    """Skor kesejajaran untuk foto apa adanya dan foto diputar 180 derajat."""
    height, width = photo_small.shape[:2]
    label = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    rec.align_stored = variance_ratio(photo_small, label)
    rec.align_rot180 = variance_ratio(np.rot90(photo_small, _HALF_TURN), label)


def inspect_pair(job: PairJob) -> PairRecord:
    """Periksa satu pasangan foto-mask. Tidak pernah melempar error karena data rusak:
    masalah dicatat di ``reasons`` sehingga pasangan itu dikeluarkan."""
    cv2.setNumThreads(1)  # paralelisme sudah di tingkat proses
    rec = PairRecord(split=job.split, stem=job.stem, image_path=job.image_path,
                     mask_path=job.mask_path, color_mask_path=job.color_mask_path)
    photo_small = _inspect_image(job, rec) if job.image_path is not None else None
    mask = None
    if job.mask_path is None:
        rec.reasons.append("foto tanpa mask")
    else:
        mask = _inspect_mask(job, rec)
    if rec.image_size and rec.mask_size and rec.image_size != rec.mask_size:
        (iw, ih), (mw, mh) = rec.image_size, rec.mask_size
        rec.reasons.append(f"ukuran foto {iw}x{ih} != mask {mw}x{mh}")
    if mask is not None and job.color_mask_path is not None:
        _inspect_color_mask(job, rec, mask)
    if mask is not None and photo_small is not None and rec.stored_size == rec.mask_size:
        _inspect_alignment(rec, photo_small, mask)
    return rec


# ---------------------------------------------------------------------------
# 3. Rangkuman lintas pasangan
# ---------------------------------------------------------------------------


def find_cross_split_duplicates(records: list[PairRecord], max_hamming: int) -> list[DuplicatePair]:
    """Cari foto di split BERBEDA yang hash persepsinya berbeda <= ``max_hamming`` bit.

    Foto yang sama di train dan test berarti kebocoran data: model diuji pada
    foto yang pernah dilihatnya saat latihan.
    """
    hashed = [r for r in records if r.phash is not None]
    values = [int(r.phash, 16) for r in hashed]  # type: ignore[arg-type]
    found: list[DuplicatePair] = []
    for i, a in enumerate(hashed):
        for j in range(i + 1, len(hashed)):
            b = hashed[j]
            if a.split == b.split:
                continue
            distance = (values[i] ^ values[j]).bit_count()
            if distance <= max_hamming:
                found.append(DuplicatePair(a.split, a.stem, b.split, b.stem, distance,
                                           a.image_sha256 is not None and a.image_sha256 == b.image_sha256))
    return found


def aggregate_color_evidence(records: list[PairRecord]) -> dict[int, ColorEvidence]:
    """Untuk setiap ID kelas: warna apa yang dipilih mayoritas foto di mask berwarna resmi."""
    votes: dict[int, Counter[int]] = defaultdict(Counter)
    pixels: dict[int, Counter[int]] = defaultdict(Counter)
    for rec in records:
        per_id: dict[int, dict[int, int]] = defaultdict(dict)
        for (class_id, rgb24), count in rec.color_pairs.items():
            per_id[class_id][rgb24] = count
            pixels[class_id][rgb24] += count
        for class_id, colors in per_id.items():
            winner = max(colors.items(), key=lambda kv: kv[1])[0]
            votes[class_id][winner] += 1
    evidence: dict[int, ColorEvidence] = {}
    for class_id in sorted(votes):
        ranked = votes[class_id].most_common()
        dominant, n_votes = ranked[0]
        n_images = sum(votes[class_id].values())
        n_pixels = sum(pixels[class_id].values())
        evidence[class_id] = ColorEvidence(
            class_id=class_id,
            dominant_rgb=unpack_rgb(dominant),
            vote_share=n_votes / n_images,
            pixel_agreement=pixels[class_id][dominant] / n_pixels,
            n_images=n_images,
            n_pixels=n_pixels,
            votes=tuple((unpack_rgb(c), n) for c, n in ranked),
        )
    return evidence
