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
    p.add_argument("--epoch-limit", type=int, default=None,
                   help="Berhenti sementara setelah epoch ini (run bisa dilanjutkan); untuk mengukur waktu per epoch.")

    _subparser(sub, "status", "Tampilkan run mana yang sudah selesai.")
    p = _subparser(sub, "evaluate", "Hitung metrik test dari checkpoint terbaik (val), sekali per run.")
    p.add_argument("--partial", action="store_true",
                   help="Izinkan evaluasi walau belum semua run selesai dilatih (bawaan: tunggu semua).")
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


def _selected_runs(args: argparse.Namespace, cfg: ProjectConfig) -> list[tuple[str, int]]:
    from floodnet_seg.training.runs import experiment_runs

    if args.all:
        runs = experiment_runs(cfg)
        return [(m, s) for m, s in runs if args.seed is None or s == args.seed]
    cfg.model(args.model)  # nama model salah -> ConfigError
    seeds = cfg.base.experiment.seeds if args.seed is None else (args.seed,)
    return [(args.model, s) for s in seeds]


def _cmd_train(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.data.cache import CacheError
    from floodnet_seg.training.runs import TrainingError
    from floodnet_seg.training.trainer import train_run
    from floodnet_seg.utils.runtime import keep_system_awake

    runs = _selected_runs(args, cfg)
    print(f"Run yang akan dikerjakan ({len(runs)}): " + ", ".join(f"{m}/seed{s}" for m, s in runs), flush=True)
    try:
        with keep_system_awake():
            for model, seed in runs:
                train_run(cfg, model, seed, epoch_limit=args.epoch_limit)
    except (TrainingError, CacheError, FileNotFoundError) as exc:
        print(f"Training berhenti: {exc}", file=sys.stderr)
        return 1
    print("Selesai. Cek kemajuan dengan `floodnet status`.")
    return 0


def _cmd_status(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.training.runs import STATE_DONE, experiment_runs, run_status

    print(f"{'Model':<16} {'Seed':>4}  {'Status':<18} {'Epoch':>7}  {'Terbaik':>7}  {'mIoU val':>8}  {'mIoU test':>9}")
    done = 0
    for model, seed in experiment_runs(cfg):
        st = run_status(cfg, model, seed)
        done += st.state == STATE_DONE
        best = f"{st.best_epoch}" if st.best_epoch is not None else "-"
        val = f"{st.best_val_miou:.4f}" if st.best_val_miou is not None else "-"
        test = f"{st.test_miou:.4f}" if st.test_miou is not None else "-"
        print(f"{model:<16} {seed:>4}  {st.state:<18} {st.epochs_done:>3}/{st.max_epochs:<3}  {best:>7}  "
              f"{val:>8}  {test:>9}")
    total = len(experiment_runs(cfg))
    print(f"\nSelesai (dilatih + dievaluasi test): {done}/{total}")
    return 0


def _evaluate_all(cfg: ProjectConfig, partial: bool) -> int:
    from floodnet_seg.training.predict import evaluate_test_run
    from floodnet_seg.training.runs import STATE_DONE, STATE_TRAINED, experiment_runs, run_status

    statuses = [run_status(cfg, m, s) for m, s in experiment_runs(cfg)]
    pending = [st for st in statuses if st.state not in (STATE_TRAINED, STATE_DONE)]
    if pending and not partial:
        print("Belum semua run selesai dilatih; test hanya dihitung sekali di akhir (aturan keras #2):",
              file=sys.stderr)
        for st in pending:
            print(f"  - {st.model} seed {st.seed}: {st.state}", file=sys.stderr)
        print("Gunakan --partial bila memang ingin mengevaluasi run yang sudah selesai saja.", file=sys.stderr)
        return 1
    for st in statuses:
        if st.state in (STATE_TRAINED, STATE_DONE):
            evaluate_test_run(cfg, st.model, st.seed)
    return 0


def _cmd_evaluate(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.data.cache import CacheError
    from floodnet_seg.training.runs import TrainingError

    try:
        return _evaluate_all(cfg, args.partial)
    except (TrainingError, CacheError, FileNotFoundError) as exc:
        print(f"Evaluasi gagal: {exc}", file=sys.stderr)
        return 1


def _cmd_all(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.data.cache import CacheError, require_cache
    from floodnet_seg.training.runs import TrainingError, experiment_runs
    from floodnet_seg.training.trainer import train_run

    try:
        if args.smoke:
            from floodnet_seg.smoke import run_smoke

            result = run_smoke(cfg)
            print(f"\nSMOKE LULUS: {len(result.train)} run dilatih & dievaluasi, efisiensi diukur, laporan di "
                  f"{result.report.summary}")
            for (model, seed), metrics in result.test.items():
                print(f"  {model:<16} seed {seed}: test mIoU {metrics['miou']:.4f}")
            return 0
        from floodnet_seg.utils.runtime import keep_system_awake

        require_cache(cfg)
        with keep_system_awake():
            for model, seed in experiment_runs(cfg):
                train_run(cfg, model, seed)
            code = _evaluate_all(cfg, partial=False)
        if code == 0:
            from floodnet_seg.evaluation.efficiency import run_efficiency
            from floodnet_seg.reporting.summary import build_report

            run_efficiency(cfg)
            build_report(cfg)
        return code
    except (TrainingError, CacheError, FileNotFoundError) as exc:
        print(f"Alur berhenti: {exc}", file=sys.stderr)
        return 1


def _cmd_efficiency(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.evaluation.efficiency import run_efficiency

    run_efficiency(cfg)
    return 0


def _cmd_report(args: argparse.Namespace, cfg: ProjectConfig) -> int:
    from floodnet_seg.reporting.results import ReportError
    from floodnet_seg.reporting.summary import build_report

    try:
        build_report(cfg)
    except (ReportError, FileNotFoundError) as exc:
        print(f"Laporan gagal dibangun: {exc}", file=sys.stderr)
        return 1
    return 0


HANDLERS: dict[str, Handler] = {
    "config": _cmd_config,
    "check": _cmd_check,
    "cache": _cmd_cache,
    "train": _cmd_train,
    "status": _cmd_status,
    "evaluate": _cmd_evaluate,
    "efficiency": _cmd_efficiency,
    "report": _cmd_report,
    "all": _cmd_all,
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
