"""Perintah ``floodnet check``: integritas data, verifikasi ID kelas, statistik kelas (PRD §5.3).

Keluaran (semua dibangun ulang setiap kali dijalankan, jangan diedit manual):
    results/data/integrity.csv       satu baris per pasangan foto-mask
    results/data/color_mapping.csv   bukti ID -> warna -> nama kelas
    results/data/class_stats.csv     frekuensi piksel & foto per kelas per split
    results/data/duplicates.csv      foto kembar/mirip antar-split
    results/data/RINGKASAN_DATA.md   ringkasan untuk dibaca manusia
    results/data/overlays/*.jpg      contoh foto + mask (setelah ID terverifikasi)
    results/splits/<split>.csv       daftar pasangan valid + SHA-256

Verifikasi ID kelas memakai rantai bukti ID (mask label) -> warna (mask berwarna
resmi) -> nama (palet resmi). Bukti per ID bisa:
    kuat        warna pilihan mayoritas foto ada di palet dan menunjuk satu kelas;
    lemah       tidak ada warna mayoritas / warnanya tidak ada di palet;
    bertentangan (hanya setelah verifikasi) bukti kuat menunjuk kelas lain dari
                yang ditulis di classes.yaml -> proses berhenti.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from floodnet_seg.config import ClassesConfig, ProjectConfig
from floodnet_seg.data.imageio import read_mask, read_rgb_oriented
from floodnet_seg.data.integrity import (
    EXIF_ORIENTATION_NORMAL,
    RGB,
    STATUS_OK,
    ColorEvidence,
    DuplicatePair,
    PairJob,
    PairRecord,
    aggregate_color_evidence,
    discover_pairs,
    find_cross_split_duplicates,
    inspect_pair,
)
from floodnet_seg.data.palette import normalize_class_name, read_palette_xlsx
from floodnet_seg.data.splits import SplitEntry, write_split_list
from floodnet_seg.utils.parallel import limit_child_blas_threads

SUMMARY_NAME = "RINGKASAN_DATA.md"
EVIDENCE_STRONG = "kuat"
EVIDENCE_WEAK = "lemah"
EVIDENCE_CONTRADICTS = "bertentangan"
ALIGN_STORED = "apa adanya"
ALIGN_ROT180 = "diputar 180°"
ALIGN_UNCLEAR = "ragu"
_TOP_VOTES_SHOWN = 3   # banyaknya warna teratas yang ditampilkan per ID di ringkasan


@dataclass(frozen=True)
class MappingRow:
    """Satu baris rantai bukti: ID (mask label) -> warna (mask berwarna) -> nama (palet)."""

    class_id: int
    n_pixels: int                    # piksel ber-ID ini di seluruh mask label (resolusi asli)
    evidence: ColorEvidence | None
    palette_name: str | None         # nama di palet resmi untuk warna pemenang
    class_name: str | None           # kelas yang diusulkan/dipakai untuk ID ini
    status: str                      # kuat / lemah / bertentangan
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ClassStat:
    split: str
    class_id: int
    class_name: str
    pixel_count: int
    pixel_fraction: float   # porsi piksel split ini
    n_images: int           # banyaknya foto yang memuat kelas ini
    image_fraction: float


@dataclass
class CheckResult:
    """Hasil lengkap ``floodnet check``."""

    records: list[PairRecord]
    duplicates: list[DuplicatePair]
    mapping: list[MappingRow]
    mapping_problems: list[str]
    observed_values: dict[int, int]
    foreign_values: tuple[int, ...]
    counts: dict[str, tuple[int, int, int, int]]   # split -> (foto, mask, valid, diharapkan)
    class_stats: list[ClassStat]
    palette: dict[str, RGB] | None
    verified: bool
    overlay_paths: list[Path]
    report_dir: Path

    @property
    def mapping_consistent(self) -> bool:
        """Tidak ada masalah global dan tidak ada ID yang buktinya bertentangan."""
        return not self.mapping_problems and all(r.status != EVIDENCE_CONTRADICTS for r in self.mapping)

    @property
    def needs_author(self) -> bool:
        """Ada temuan yang harus diputuskan penulis (aturan keras #3)."""
        return bool(self.foreign_values) or (self.verified and not self.mapping_consistent)

    @property
    def summary_path(self) -> Path:
        return self.report_dir / SUMMARY_NAME


# ---------------------------------------------------------------------------
# Langkah-langkah pemeriksaan
# ---------------------------------------------------------------------------


def _inspect_all(jobs: list[PairJob], workers: int, progress: bool) -> list[PairRecord]:
    """Jalankan ``inspect_pair`` untuk semua pekerjaan, paralel bila ``workers`` > 1."""
    def run(iterator: Iterable[PairRecord]) -> list[PairRecord]:
        return list(tqdm(iterator, total=len(jobs), disable=not progress, desc="Memeriksa", unit="pasang"))

    if workers <= 1:
        return run(map(inspect_pair, jobs))
    limit_child_blas_threads()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return run(pool.map(inspect_pair, jobs))


def _observed_values(records: list[PairRecord]) -> dict[int, int]:
    totals: dict[int, int] = defaultdict(int)
    for rec in records:
        for value, count in rec.value_counts.items():
            totals[value] += count
    return dict(sorted(totals.items()))


def build_mapping(
    observed: dict[int, int],
    evidence: dict[int, ColorEvidence],
    palette: dict[str, RGB] | None,
    classes: ClassesConfig,
    min_vote_share: float,
) -> tuple[list[MappingRow], list[str]]:
    """Susun rantai bukti ID -> warna -> nama untuk setiap nilai piksel yang muncul.

    Sebelum verifikasi, ``class_name`` adalah USULAN: dari bukti kuat, atau dari
    eliminasi bila tepat satu ID lemah dan tepat satu kelas tersisa. Setelah
    verifikasi, ``class_name`` diambil dari classes.yaml dan dibandingkan dengan bukti.

    Returns:
        (baris per ID, daftar masalah global).
    """
    rgb_to_name = {rgb: name for name, rgb in (palette or {}).items()}
    name_to_class = {normalize_class_name(c.name): c for c in classes.classes}
    id_to_class = {c.id: c for c in classes.classes} if classes.verified else {}

    drafts: list[tuple[int, ColorEvidence | None, str | None, str | None, list[str]]] = []
    for class_id in observed:
        ev = evidence.get(class_id)
        notes: list[str] = []
        palette_name = rgb_to_name.get(ev.dominant_rgb) if ev else None
        evidence_class = name_to_class.get(palette_name) if palette_name else None
        if ev is None:
            notes.append("tidak ada bukti warna")
        else:
            if ev.vote_share <= min_vote_share:
                notes.append(f"warna pemenang hanya dipilih {ev.vote_share:.0%} foto")
            if palette is not None and palette_name is None:
                notes.append(f"warna pemenang {ev.dominant_rgb} tidak ada di palet resmi")
        if palette_name is not None and evidence_class is None:
            notes.append(f"nama palet '{palette_name}' tidak cocok dengan kelas di classes.yaml")
        strong_name = evidence_class.name if (evidence_class is not None and not notes) else None
        drafts.append((class_id, ev, palette_name, strong_name, notes))

    rows: list[MappingRow] = []
    if classes.verified:
        for class_id, ev, palette_name, strong_name, notes in drafts:
            cls = id_to_class.get(class_id)
            name = cls.name if cls else None
            if strong_name is not None and strong_name != name:
                status = EVIDENCE_CONTRADICTS
                notes = notes + [f"bukti warna menunjuk {strong_name}, classes.yaml menulis {name}"]
            else:
                status = EVIDENCE_STRONG if strong_name is not None else EVIDENCE_WEAK
            rows.append(MappingRow(class_id, observed[class_id], ev, palette_name, name, status, tuple(notes)))
    else:
        strong_names = {d[3] for d in drafts if d[3] is not None}
        leftover_classes = [c.name for c in classes.ordered() if c.name not in strong_names]
        weak_ids = [d[0] for d in drafts if d[3] is None]
        for class_id, ev, palette_name, strong_name, notes in drafts:
            if strong_name is not None:
                rows.append(MappingRow(class_id, observed[class_id], ev, palette_name, strong_name,
                                       EVIDENCE_STRONG, tuple(notes)))
                continue
            name = None
            if len(weak_ids) == 1 and len(leftover_classes) == 1:
                name = leftover_classes[0]
                notes = notes + [f"diusulkan sebagai {name} karena eliminasi (satu-satunya ID & kelas tersisa)"]
            rows.append(MappingRow(class_id, observed[class_id], ev, palette_name, name, EVIDENCE_WEAK, tuple(notes)))

    problems: list[str] = []
    if palette is None:
        problems.append("palet resmi tidak ditemukan, rantai ID -> nama tidak lengkap")
    if len(observed) != classes.num_classes:
        problems.append(f"ada {len(observed)} nilai piksel berbeda di mask, padahal jumlah kelas {classes.num_classes}")
    named = [r.class_name for r in rows if r.class_name]
    if len(set(named)) != len(named):
        problems.append("lebih dari satu ID menunjuk kelas yang sama")
    unnamed_ids = [r.class_id for r in rows if r.class_name is None]
    if unnamed_ids:
        problems.append(f"ID tanpa kelas: {unnamed_ids}")
    missing = sorted(c.name for c in classes.classes if c.name not in named)
    if missing:
        problems.append(f"kelas tanpa ID di data: {', '.join(missing)}")
    if classes.verified and palette is not None:
        for c in classes.classes:
            official = palette.get(normalize_class_name(c.name))
            if official is not None and c.color is not None and tuple(c.color) != official:
                problems.append(f"warna {c.name} di classes.yaml {tuple(c.color)} != palet resmi {official}")
    return rows, problems


def _class_stats(records: list[PairRecord], splits: tuple[str, ...], names: dict[int, str]) -> list[ClassStat]:
    """Frekuensi piksel & foto per kelas per split, hanya dari pasangan valid."""
    stats: list[ClassStat] = []
    for split in splits:
        valid = [r for r in records if r.split == split and r.status == STATUS_OK]
        total_pixels = sum(sum(r.value_counts.values()) for r in valid)
        for class_id in sorted(names):
            pixels = sum(r.value_counts.get(class_id, 0) for r in valid)
            images = sum(1 for r in valid if r.value_counts.get(class_id, 0) > 0)
            stats.append(ClassStat(
                split=split,
                class_id=class_id,
                class_name=names[class_id],
                pixel_count=pixels,
                pixel_fraction=pixels / total_pixels if total_pixels else 0.0,
                n_images=images,
                image_fraction=images / len(valid) if valid else 0.0,
            ))
    return stats


def _class_names(cfg: ProjectConfig, observed: dict[int, int], mapping: list[MappingRow]) -> dict[int, str]:
    """Nama untuk setiap ID: dari classes.yaml bila terverifikasi, selain itu usulan dari bukti."""
    if cfg.classes.verified:
        return {int(c.id): c.name for c in cfg.classes.classes if c.id is not None}  # type: ignore[arg-type]
    by_id = {r.class_id: r.class_name for r in mapping}
    return {v: f"ID {v} ({by_id.get(v) or '?'})" for v in observed}


def alignment_verdict(rec: PairRecord, margin: float) -> str | None:
    """Mana yang lebih sejajar dengan mask: foto apa adanya atau diputar 180 derajat."""
    if rec.align_stored is None or rec.align_rot180 is None:
        return None
    gain = (rec.align_stored - rec.align_rot180) / rec.align_stored
    if gain >= margin:
        return ALIGN_ROT180
    if gain <= -margin:
        return ALIGN_STORED
    return ALIGN_UNCLEAR


# ---------------------------------------------------------------------------
# Penulisan keluaran
# ---------------------------------------------------------------------------


def _rel(path: Path | None, base: Path) -> str:
    if path is None:
        return ""
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def _write_csv(path: Path, header: list[str], rows: Iterable[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _rgb_text(rgb: tuple[int, int, int] | None) -> str:
    return "" if rgb is None else f"({rgb[0]}, {rgb[1]}, {rgb[2]})"


def _num(value: float | None, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _write_tables(result: CheckResult, cfg: ProjectConfig) -> None:
    paths = cfg.base.paths
    out = result.report_dir
    margin = cfg.base.check.alignment_margin

    def record_rows() -> Iterator[list[object]]:
        for r in result.records:
            iw, ih = r.image_size or ("", "")
            mw, mh = r.mask_size or ("", "")
            yield [r.split, r.stem, r.status, "; ".join(r.reasons),
                   _rel(r.image_path, paths.raw_root), _rel(r.mask_path, paths.raw_root),
                   _rel(r.color_mask_path, paths.color_masks_root),
                   iw, ih, mw, mh, r.exif_orientation if r.exif_orientation is not None else "",
                   _num(r.align_stored), _num(r.align_rot180), alignment_verdict(r, margin) or "",
                   " ".join(str(v) for v in sorted(r.value_counts)),
                   " ".join(str(v) for v in r.foreign_values),
                   r.image_sha256 or "", r.mask_sha256 or "", r.phash or ""]

    _write_csv(out / "integrity.csv",
               ["split", "stem", "status", "reasons", "image", "mask", "color_mask", "image_w", "image_h",
                "mask_w", "mask_h", "exif_orientation", "align_stored", "align_rot180", "align_better",
                "mask_values", "foreign_values", "image_sha256", "mask_sha256", "phash"],
               record_rows())
    _write_csv(out / "color_mapping.csv",
               ["class_id", "mask_pixels", "dominant_rgb", "vote_share", "pixel_agreement", "n_images",
                "votes", "palette_name", "class_name", "evidence", "notes"],
               ([m.class_id, m.n_pixels, _rgb_text(m.evidence.dominant_rgb if m.evidence else None),
                 _num(m.evidence.vote_share if m.evidence else None),
                 _num(m.evidence.pixel_agreement if m.evidence else None),
                 m.evidence.n_images if m.evidence else "",
                 " ".join(f"{_rgb_text(c)}x{n}" for c, n in m.evidence.votes) if m.evidence else "",
                 m.palette_name or "", m.class_name or "", m.status, "; ".join(m.notes)]
                for m in result.mapping))
    _write_csv(out / "class_stats.csv",
               ["split", "class_id", "class_name", "pixel_count", "pixel_fraction", "n_images", "image_fraction"],
               ([s.split, s.class_id, s.class_name, s.pixel_count, _num(s.pixel_fraction, 8), s.n_images,
                 _num(s.image_fraction)] for s in result.class_stats))
    _write_csv(out / "duplicates.csv",
               ["split_a", "stem_a", "split_b", "stem_b", "hamming", "same_file"],
               ([d.split_a, d.stem_a, d.split_b, d.stem_b, d.hamming, d.same_file] for d in result.duplicates))


def _write_split_lists(result: CheckResult, cfg: ProjectConfig) -> None:
    raw_root = cfg.base.paths.raw_root
    for split in cfg.base.dataset.splits:
        entries = [
            SplitEntry(stem=r.stem, image=_rel(r.image_path, raw_root), mask=_rel(r.mask_path, raw_root),
                       image_sha256=r.image_sha256 or "", mask_sha256=r.mask_sha256 or "")
            for r in result.records if r.split == split and r.status == STATUS_OK
        ]
        write_split_list(cfg.base.paths.splits_dir, split, entries)


def color_lut_bgr(classes: ClassesConfig) -> np.ndarray:
    """Tabel ID -> warna (urutan BGR untuk OpenCV). ID tanpa kelas berwarna hitam."""
    classes.require_verified()
    lut = np.zeros((np.iinfo(np.uint8).max + 1, 3), dtype=np.uint8)
    for c in classes.classes:
        r, g, b = c.color  # type: ignore[misc]
        lut[int(c.id)] = (b, g, r)  # type: ignore[arg-type]
    return lut


def _overlay(rec: PairRecord, lut: np.ndarray, width: int, alpha: float) -> np.ndarray:
    """Panel [foto | foto + warna kelas], foto dibaca dengan rotasi EXIF (sama seperti cache)."""
    image = cv2.cvtColor(read_rgb_oriented(rec.image_path), cv2.COLOR_RGB2BGR)  # type: ignore[arg-type]
    mask = read_mask(rec.mask_path)  # type: ignore[arg-type]
    size = (width, round(mask.shape[0] * width / mask.shape[1]))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return np.concatenate([image, cv2.addWeighted(image, 1 - alpha, lut[mask], alpha, 0)], axis=1)


def _write_overlays(result: CheckResult, cfg: ProjectConfig) -> list[Path]:
    """Contoh acak per split + contoh foto bertag rotasi EXIF, untuk diperiksa dengan mata."""
    chk = cfg.base.check
    out_dir = result.report_dir / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    lut = color_lut_bgr(cfg.classes)
    rng = np.random.default_rng(chk.overlay_seed)
    picks: list[tuple[str, PairRecord]] = []
    for split in cfg.base.dataset.splits:
        valid = [r for r in result.records if r.split == split and r.status == STATUS_OK]
        if valid:
            chosen = rng.choice(len(valid), size=min(chk.overlay_samples_per_split, len(valid)), replace=False)
            picks += [("acak", valid[i]) for i in sorted(chosen.tolist())]
    rotated = [r for r in result.records
               if r.status == STATUS_OK and r.exif_orientation not in (None, EXIF_ORIENTATION_NORMAL)]
    if rotated:
        chosen = rng.choice(len(rotated), size=min(chk.overlay_exif_samples, len(rotated)), replace=False)
        picks += [("exif", rotated[i]) for i in sorted(chosen.tolist())]
    written: list[Path] = []
    for tag, rec in picks:
        path = out_dir / f"{tag}_{rec.split}_{rec.stem}.jpg"
        cv2.imwrite(str(path), _overlay(rec, lut, chk.overlay_width, chk.overlay_alpha))
        written.append(path)
    return written


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def render_summary(result: CheckResult, cfg: ProjectConfig) -> str:
    """Susun RINGKASAN_DATA.md (bahasa Indonesia)."""
    ds, chk = cfg.base.dataset, cfg.base.check
    lines: list[str] = [
        "# Ringkasan Data FloodNet (Fase 2)",
        "",
        "> Dibuat otomatis oleh `floodnet check`. Jangan diedit manual; jalankan ulang perintahnya.",
        f"> Waktu: {datetime.now().astimezone().isoformat(timespec='seconds')} · "
        f"hash konfigurasi `{cfg.config_hash[:12]}`",
        "",
        "## 1. Jumlah pasangan per split",
        "",
        "| Split | Foto | Mask | Valid | Diharapkan (README) | Selisih |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, (n_img, n_mask, n_valid, expected) in result.counts.items():
        lines.append(f"| {split} | {n_img} | {n_mask} | {n_valid} | {expected} | {n_valid - expected:+d} |")

    excluded = [r for r in result.records if r.status != STATUS_OK]
    lines += ["", "## 2. Pasangan yang dikeluarkan", ""]
    if excluded:
        lines += ["| Split | Stem | Alasan |", "|---|---|---|"]
        lines += [f"| {r.split} | {r.stem} | {'; '.join(r.reasons)} |" for r in excluded]
    else:
        lines.append("Tidak ada. Semua foto punya mask, keduanya terbaca, dan ukurannya sama (setelah rotasi EXIF).")

    lines += ["", "## 3. Nilai piksel di mask label (seluruh split, resolusi asli)", "",
              "| Nilai | Jumlah piksel |", "|---:|---:|"]
    lines += [f"| {v} | {n:,} |" for v, n in result.observed_values.items()]
    if result.verified:
        if result.foreign_values:
            lines += ["", f"**NILAI ASING: {list(result.foreign_values)}** — tidak termasuk ID kelas di "
                      "classes.yaml. Berhenti dan tanya penulis sebelum memetakan (aturan keras #3)."]
        else:
            lines += ["", "Semua nilai termasuk ID kelas di `configs/classes.yaml`; tidak ada nilai asing."]

    lines += ["", "## 4. Verifikasi ID kelas: ID → warna → nama", "",
              "ID dari mask label; warna dari mask berwarna resmi (1024×1024; mask label diperkecil *nearest* "
              "agar sejajar); nama dari palet resmi `ColorPalette-Values.xlsx`. Setiap foto memilih warna yang "
              "paling banyak menutupi piksel ber-ID itu; bukti **kuat** bila warna pemenang dipilih "
              f"> {chk.min_color_vote_share:.0%} foto dan ada di palet.", "",
              f"| ID | Warna pemenang | Suara foto | Piksel sewarna | Foto | {_TOP_VOTES_SHOWN} warna teratas "
              "(jumlah foto) | Nama di palet | Kelas | Bukti | Catatan |",
              "|---:|---|---:|---:|---:|---|---|---|---|---|"]
    for m in result.mapping:
        ev = m.evidence
        top = "; ".join(f"{_rgb_text(c)}×{n}" for c, n in ev.votes[:_TOP_VOTES_SHOWN]) if ev else "-"
        lines.append(f"| {m.class_id} | {_rgb_text(ev.dominant_rgb if ev else None)} | "
                     f"{_pct(ev.vote_share) if ev else '-'} | {_pct(ev.pixel_agreement) if ev else '-'} | "
                     f"{ev.n_images if ev else '-'} | {top} | {m.palette_name or '-'} | {m.class_name or '-'} | "
                     f"{m.status} | {'; '.join(m.notes) or '-'} |")
    lines.append("")
    if result.mapping_consistent:
        lines.append("**Rantai bukti konsisten**: setiap nilai piksel menunjuk tepat satu kelas dan tidak ada "
                     "bukti yang bertentangan." + (" ID berbukti *lemah* dijelaskan di kolom catatan."
                                                   if any(m.status == EVIDENCE_WEAK for m in result.mapping)
                                                   else ""))
    else:
        lines += ["**Rantai bukti belum konsisten:**", ""] + [f"- {p}" for p in result.mapping_problems]
        lines += [f"- ID {m.class_id}: {'; '.join(m.notes)}" for m in result.mapping
                  if m.status == EVIDENCE_CONTRADICTS]
    lines.append(f"Status `configs/classes.yaml`: {'TERVERIFIKASI' if result.verified else 'belum diverifikasi'}"
                 + (f" — {cfg.classes.verification_note}" if result.verified else "") + ".")

    lines += ["", "## 5. Duplikat antar-split (hash persepsi)", ""]
    exact = [d for d in result.duplicates if d.hamming == 0]
    lines.append(f"Ambang: beda ≤ {chk.near_duplicate_max_hamming} bit dari {chk.phash_hash_size ** 2} bit. "
                 f"Ditemukan {len(result.duplicates)} pasangan ({len(exact)} identik secara visual, "
                 f"{sum(d.same_file for d in result.duplicates)} berkas identik). Dilaporkan saja; split resmi "
                 "tidak diubah (K7).")
    if result.duplicates:
        lines += ["", "| Split A | Stem A | Split B | Stem B | Beda bit | Berkas sama |", "|---|---|---|---|---:|---|"]
        lines += [f"| {d.split_a} | {d.stem_a} | {d.split_b} | {d.stem_b} | {d.hamming} | "
                  f"{'ya' if d.same_file else 'tidak'} |" for d in result.duplicates]

    lines += ["", "## 6. Orientasi EXIF dan kesejajaran foto–mask", "",
              "Skor kesejajaran = variasi warna foto di dalam kelas / variasi total (kecil = mask pas dengan foto). "
              f"Dibandingkan antara foto apa adanya dan foto diputar 180°; beda relatif ≥ {chk.alignment_margin:.0%} "
              "dianggap jelas.", "",
              f"| Tag EXIF Orientation | Foto | Lebih sejajar {ALIGN_STORED} | Lebih sejajar {ALIGN_ROT180} | "
              f"{ALIGN_UNCLEAR.capitalize()} |", "|---|---:|---:|---:|---:|"]
    by_tag: dict[str, list[PairRecord]] = defaultdict(list)
    for r in result.records:
        if r.status == STATUS_OK:
            by_tag["tidak ada" if r.exif_orientation is None else str(r.exif_orientation)].append(r)
    for tag in sorted(by_tag):
        verdicts = [alignment_verdict(r, chk.alignment_margin) for r in by_tag[tag]]
        lines.append(f"| {tag} | {len(by_tag[tag])} | {verdicts.count(ALIGN_STORED)} | "
                     f"{verdicts.count(ALIGN_ROT180)} | {verdicts.count(ALIGN_UNCLEAR)} |")
    lines += ["", "Aturan proyek: foto selalu dibaca **dengan rotasi EXIF diterapkan** "
              "(`floodnet_seg.data.imageio.read_rgb_oriented`), karena pada data FloodNet mask sejajar dengan foto "
              "setelah rotasi itu. Skor otomatis bisa keliru pada foto yang didominasi satu permukaan seragam "
              "(mis. air); kasus yang bertentangan dengan aturan ini diperiksa dengan mata (lihat overlay)."]

    lines += ["", "## 7. Distribusi kelas (ketidakseimbangan kelas)", "",
              "Porsi piksel = bagian dari seluruh piksel split. Porsi foto = bagian foto yang memuat kelas itu.", ""]
    splits = list(ds.splits)
    header = ["Kelas"] + [f"% piksel {s}" for s in splits] + [f"% foto {s}" for s in splits]
    lines += ["| " + " | ".join(header) + " |", "|---" + "|---:" * (len(header) - 1) + "|"]
    by_key = {(s.split, s.class_id): s for s in result.class_stats}
    for class_id in sorted({s.class_id for s in result.class_stats}):
        name = by_key[(splits[0], class_id)].class_name
        cells = [_pct(by_key[(s, class_id)].pixel_fraction) for s in splits]
        cells += [_pct(by_key[(s, class_id)].image_fraction) for s in splits]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "## 8. Contoh overlay (periksa dengan mata)", ""]
    if result.overlay_paths:
        lines.append("Kiri: foto (rotasi EXIF diterapkan). Kanan: foto + warna kelas. Mask harus pas dengan objek.")
        lines += [f"- `overlays/{p.name}`" for p in result.overlay_paths]
    else:
        lines.append("Belum dibuat; dibuat setelah ID kelas terverifikasi.")

    lines += ["", "## Langkah berikutnya", ""]
    if result.needs_author:
        lines.append("**Berhenti: ada temuan yang harus diputuskan penulis** (lihat bagian 3–4).")
    elif not result.verified:
        lines.append("Bila rantai bukti di bagian 4 konsisten: isi `id` dan `color` di `configs/classes.yaml` "
                     "sesuai kolom Kelas, isi `verification_note`, ubah `verified: true`, lalu jalankan ulang "
                     "`floodnet check`.")
    else:
        lines.append("Data siap. Lanjut `floodnet cache`.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Fungsi utama
# ---------------------------------------------------------------------------


def run_check(cfg: ProjectConfig, num_workers: int | None = None, progress: bool = True) -> CheckResult:
    """Jalankan seluruh pemeriksaan data dan tulis semua keluaran.

    Args:
        cfg: konfigurasi proyek.
        num_workers: banyaknya proses paralel; bawaan ``check.num_workers``.
        progress: tampilkan bilah kemajuan.
    """
    base = cfg.base
    workers = base.check.num_workers if num_workers is None else num_workers
    jobs, orphans = discover_pairs(base)
    records = _inspect_all(jobs, workers, progress) + orphans

    observed = _observed_values(records)
    foreign: tuple[int, ...] = ()
    if cfg.classes.verified:
        known = {int(c.id) for c in cfg.classes.classes}  # type: ignore[arg-type]
        foreign = tuple(v for v in observed if v not in known)
        for rec in records:
            rec.foreign_values = tuple(v for v in rec.value_counts if v not in known)

    palette = read_palette_xlsx(base.paths.color_palette_xlsx) if base.paths.color_palette_xlsx.is_file() else None
    evidence = aggregate_color_evidence(records)
    mapping, problems = build_mapping(observed, evidence, palette, cfg.classes, base.check.min_color_vote_share)

    counts: dict[str, tuple[int, int, int, int]] = {}
    for split in base.dataset.splits:
        in_split = [r for r in records if r.split == split]
        counts[split] = (
            sum(r.image_path is not None for r in in_split),
            sum(r.mask_path is not None for r in in_split),
            sum(r.status == STATUS_OK for r in in_split),
            base.dataset.expected_counts[split],
        )

    result = CheckResult(
        records=records,
        duplicates=find_cross_split_duplicates(records, base.check.near_duplicate_max_hamming),
        mapping=mapping,
        mapping_problems=problems,
        observed_values=observed,
        foreign_values=foreign,
        counts=counts,
        class_stats=_class_stats(records, base.dataset.splits, _class_names(cfg, observed, mapping)),
        palette=palette,
        verified=cfg.classes.verified,
        overlay_paths=[],
        report_dir=base.paths.data_report_dir,
    )
    _write_tables(result, cfg)
    _write_split_lists(result, cfg)
    if result.verified and not result.needs_author:
        result.overlay_paths = _write_overlays(result, cfg)
    result.summary_path.write_text(render_summary(result, cfg), encoding="utf-8")
    return result
