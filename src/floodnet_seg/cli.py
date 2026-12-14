"""Antarmuka perintah ``floodnet`` (PRD §12).

Setiap perintah selalu memuat dan memvalidasi ``configs/`` lebih dulu, sehingga
konfigurasi yang rusak ketahuan sebelum pekerjaan apa pun dimulai.

Perintah yang belum dibangun menampilkan fase pembangunannya (PRD §16) dan
keluar dengan kode 1.

Kode keluar: 0 = berhasil; 1 = gagal atau perlu keputusan penulis;
2 = argumen/konfigurasi tidak valid.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from floodnet_seg import __version__
from floodnet_seg.config import ConfigError, ProjectConfig, load_config

# Fase tempat tiap perintah yang belum tersedia akan dibangun (PRD §16).
PLANNED_PHASE: dict[str, int] = {
    "train": 3,
    "status": 3,
    "evaluate": 3,
    "all": 3,
    "efficiency": 4,
    "report": 4,
}

Handler = Callable[[argparse.Namespace, ProjectConfig], int]


def _add_help(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-h", "--help", action="help", help="Tampilkan bantuan ini lalu keluar.")


def _subparser(sub: argparse._SubParsersAction, name: str, help_text: str) -> argparse.ArgumentParser:
    parser = sub.add_parser(name, help=help_text, description=help_text, add_help=False)
    _add_help(parser)
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Susun parser argumen untuk semua perintah ``floodnet``."""
    parser = argparse.ArgumentParser(
        prog="floodnet",
        description=(
            "Segmentasi semantik multikelas (10 kelas) citra drone pascabanjir FloodNet: "
            "U-Net + ResNet-34 vs DeepLabV3+ + ResNet-50, kontrol DeepLabV3+ + ResNet-34."
        ),
        add_help=False,
    )
    _add_help(parser)
    parser.add_argument("--version", action="version", version=f"floodnet-seg {__version__}",
                        help="Tampilkan versi paket lalu keluar.")
    parser.add_argument("--config-dir", type=Path, default=None,
                        help="Folder konfigurasi (bawaan: configs/ di akar proyek).")
    sub = parser.add_subparsers(dest="command", required=True, metavar="PERINTAH")

    _subparser(sub, "config", "Muat & validasi configs/, tampilkan ringkasan dan hash konfigurasi.")
    p = _subparser(sub, "check", "Integritas data, verifikasi ID kelas dari mask, statistik kelas, daftar split.")
    p.add_argument("--workers", type=int, default=None, help="Proses paralel (bawaan: check.num_workers).")
    p = _subparser(sub, "cache", "Perkecil foto & mask ke ukuran cache (sekali saja).")
    p.add_argument("--workers", type=int, default=None, help="Proses paralel (bawaan: preprocess.cache_num_workers).")

    p = _subparser(sub, "train", "Latih model. Contoh: floodnet train --model m1_unet_r34 --seed 42")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", help="Nama model sesuai configs/models/<nama>.yaml.")
    target.add_argument("--all", action="store_true", help="Semua run sesuai urutan experiment di base.yaml.")
    p.add_argument("--seed", type=int, default=None,
                   help="Seed run; bila kosong, semua seed di experiment.seeds.")

    _subparser(sub, "status", "Tampilkan run mana yang sudah selesai.")
    _subparser(sub, "evaluate", "Hitung metrik test dari checkpoint terbaik (val).")
    _subparser(sub, "efficiency", "Ukur parameter, GFLOPs, dan latensi tiap model.")
    _subparser(sub, "report", "Bangun ulang tabel, statistik, grafik, dan RINGKASAN.md dari hasil mentah.")

    p = _subparser(sub, "all", "Jalankan seluruh alur ujung ke ujung.")
    p.add_argument("--smoke", action="store_true", help="Uji jalur cepat pada data sintetis -> results_smoke/.")
    return parser


def _cmd_config(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    base = cfg.base
    raw = base.paths.raw_root
    print(f"Konfigurasi      : {cfg.config_dir}")
    print(f"Hash konfigurasi : {cfg.config_hash}")
    print(f"Data mentah      : {raw} ({'ada' if raw.is_dir() else 'TIDAK ADA'})")
    print(f"Ukuran cache     : {base.preprocess.cache_width}x{base.preprocess.cache_height}")
    print(f"Latih            : crop {base.train.crop_size}, batch {base.train.batch_size}, "
          f"epoch maks {base.train.max_epochs}, patience {base.train.early_stopping.patience}")
    print(f"Optimizer        : {base.train.optimizer.name}, lr {base.train.optimizer.lr:g}, "
          f"weight decay {base.train.optimizer.weight_decay:g}")
    print(f"Seed             : {', '.join(str(s) for s in base.experiment.seeds)}")
    print("Model            :")
    for name in base.experiment.models:
        m = cfg.model(name)
        print(f"  {m.id} {name:<16} {m.display_name} ({m.role})")
    status = "TERVERIFIKASI" if cfg.classes.verified else "BELUM diverifikasi (jalankan `floodnet check`, Fase 2)"
    print(f"Kelas            : {cfg.classes.num_classes}, ID {status}")
    return 0


def _cmd_check(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.data.check import run_check  # impor lambat: CLI tetap cepat untuk --help
    from floodnet_seg.data.integrity import STATUS_OK, DataLayoutError

    try:
        result = run_check(cfg, num_workers=args.workers)
    except DataLayoutError as exc:
        print(f"Struktur data tidak sesuai: {exc}", file=sys.stderr)
        return 1
    print()
    for split, (n_img, n_mask, n_valid, expected) in result.counts.items():
        print(f"{split:<6}: {n_img} foto, {n_mask} mask, {n_valid} valid (README: {expected})")
    excluded = sum(r.status != STATUS_OK for r in result.records)
    print(f"Dikeluarkan      : {excluded}")
    print(f"Nilai piksel mask: {sorted(result.observed_values)}")
    print(f"Duplikat antar-split (hash persepsi): {len(result.duplicates)}")
    print(f"Rantai ID -> warna -> nama: {'KONSISTEN' if result.mapping_consistent else 'BELUM KONSISTEN'}")
    for problem in result.mapping_problems:
        print(f"  - {problem}")
    print(f"Ringkasan        : {result.summary_path}")
    if result.foreign_values:
        print(f"\nBERHENTI: nilai asing di mask {list(result.foreign_values)}. "
              "Tanyakan ke penulis sebelum memetakan (aturan keras #3).", file=sys.stderr)
        return 1
    if result.needs_author:
        print("\nBERHENTI: classes.yaml tidak cocok dengan bukti dari data. Lihat ringkasan.", file=sys.stderr)
        return 1
    if not result.verified:
        print("\nID kelas BELUM diverifikasi. Bila rantai bukti konsisten, isi configs/classes.yaml "
              "(id, color, verified: true) lalu jalankan ulang `floodnet check`.")
    else:
        print("\nData siap. Lanjut `floodnet cache`.")
    return 0


def _cmd_cache(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.data.cache import CacheError, run_cache

    try:
        result = run_cache(cfg, num_workers=args.workers)
    except (CacheError, FileNotFoundError) as exc:
        print(f"Cache gagal: {exc}", file=sys.stderr)
        return 1
    for split, (total, written) in result.counts.items():
        print(f"{split:<6}: {total} pasangan ({written} baru, {total - written} sudah ada)")
    print(f"Manifest: {result.manifest_path}")
    return 0


def _not_ready(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    phase = PLANNED_PHASE[args.command]
    print(f"Perintah '{args.command}' belum tersedia; dibangun di Fase {phase} (PRD §16).", file=sys.stderr)
    return 1


HANDLERS: dict[str, Handler] = {
    "config": _cmd_config,
    "check": _cmd_check,
    "cache": _cmd_cache,
    **{name: _not_ready for name in PLANNED_PHASE},
}


def _use_utf8_output() -> None:
    """Pastikan teks berhuruf non-ASCII tetap tercetak walau keluaran dialihkan ke berkas log (Windows)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    """Titik masuk perintah ``floodnet``; mengembalikan kode keluar (0 = berhasil)."""
    _use_utf8_output()
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config_dir)
    except ConfigError as exc:
        print(f"Konfigurasi tidak valid: {exc}", file=sys.stderr)
        return 2
    try:
        return HANDLERS[args.command](args, cfg)
    except ConfigError as exc:  # mis. ID kelas belum diverifikasi
        print(f"Tidak bisa dilanjutkan: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
