"""`floodnet all --smoke`: seluruh alur proyek pada data sintetis kecil (PRD §11.1, §16 F3).

Tujuannya bukan angka bagus, melainkan memastikan SEMUA langkah tersambung dan tidak
error sebelum menghabiskan belasan jam GPU: buat data -> check -> cache -> latih
semua model & seed -> evaluasi test -> efisiensi -> laporan.

Konfigurasi smoke diturunkan dari konfigurasi asli: semua nilai sama kecuali ukuran
yang diganti dengan bagian ``smoke`` di base.yaml. Keluaran ke ``paths.smoke_results_root``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import shutil
from collections.abc import Callable
from dataclasses import dataclass

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.cache import run_cache
from floodnet_seg.data.check import run_check
from floodnet_seg.evaluation.efficiency import run_efficiency
from floodnet_seg.reporting.summary import ReportResult, build_report
from floodnet_seg.training.predict import evaluate_test_run
from floodnet_seg.training.runs import TrainingError, experiment_runs
from floodnet_seg.training.trainer import TrainOutcome, train_run
from floodnet_seg.utils.synthetic import SyntheticSpec, make_synthetic_floodnet


@dataclass(frozen=True)
class SmokeResult:
    config: ProjectConfig
    train: list[TrainOutcome]
    test: dict[tuple[str, int], dict[str, float]]
    report: ReportResult


def smoke_config(cfg: ProjectConfig) -> ProjectConfig:
    """Turunkan konfigurasi smoke: ukuran kecil, folder terpisah, tanpa unduh bobot."""
    b, sm = cfg.base, cfg.base.smoke
    root = b.paths.smoke_results_root
    paths = dataclasses.replace(
        b.paths,
        raw_root=root / "raw",
        color_masks_root=root / "color_masks",
        color_palette_xlsx=root / "color_masks" / "ColorPalette-Values.xlsx",
        cache_root=root / "cache",
        results_root=root,
        data_report_dir=root / "data",
        splits_dir=root / "splits",
    )
    train = dataclasses.replace(
        b.train,
        crop_size=sm.crop_size,
        batch_size=sm.batch_size,
        max_epochs=sm.max_epochs,
        scheduler=dataclasses.replace(b.train.scheduler, warmup_epochs=sm.warmup_epochs),
        early_stopping=dataclasses.replace(b.train.early_stopping, patience=sm.patience),
    )
    base = dataclasses.replace(
        b,
        paths=paths,
        dataset=dataclasses.replace(b.dataset, expected_counts=dict(sm.counts)),
        preprocess=dataclasses.replace(b.preprocess, cache_width=sm.cache_width, cache_height=sm.cache_height,
                                       cache_num_workers=sm.num_workers),
        check=dataclasses.replace(b.check, num_workers=sm.num_workers),
        experiment=dataclasses.replace(b.experiment, seeds=sm.seeds),
        train=train,
        loader=dataclasses.replace(b.loader, train_workers=sm.num_workers, eval_workers=sm.num_workers),
    )
    models = cfg.models if sm.pretrained else {
        name: dataclasses.replace(m, encoder_weights=None) for name, m in cfg.models.items()}
    smoke_hash = hashlib.sha256(f"{cfg.config_hash}:smoke".encode()).hexdigest()
    return dataclasses.replace(cfg, base=base, models=models, config_hash=smoke_hash)


def prepare_smoke_data(scfg: ProjectConfig) -> None:
    """Buat data sintetis baru lalu jalankan check & cache seperti pada data asli."""
    cfg_classes = scfg.classes
    cfg_classes.require_verified()
    root = scfg.base.paths.smoke_results_root
    if root.exists():
        shutil.rmtree(root)  # folder smoke selalu dibuat ulang dari nol
    sm = scfg.base.smoke
    spec = SyntheticSpec(
        counts=dict(sm.counts), width=sm.raw_width, height=sm.raw_height, color_mask_size=sm.color_mask_size,
        class_names={int(c.id): c.name for c in cfg_classes.classes},  # type: ignore[arg-type]
        class_colors={int(c.id): tuple(c.color) for c in cfg_classes.classes},  # type: ignore[arg-type, misc]
        seed=sm.data_seed, noise_std=sm.noise_std, jpeg_quality=sm.jpeg_quality,
    )
    make_synthetic_floodnet(scfg.base, spec)
    check = run_check(scfg, num_workers=sm.num_workers, progress=False)
    if check.needs_author or not check.mapping_consistent:
        raise TrainingError(f"Smoke: pemeriksaan data sintetis gagal, lihat {check.summary_path}")
    run_cache(scfg, num_workers=sm.num_workers, progress=False)


def run_smoke(cfg: ProjectConfig, log: Callable[[str], None] = print) -> SmokeResult:
    """Jalankan alur lengkap pada data sintetis; error apa pun = smoke gagal."""
    scfg = smoke_config(cfg)
    log(f"Smoke: data sintetis -> {scfg.base.paths.smoke_results_root}")
    prepare_smoke_data(scfg)
    outcomes = [train_run(scfg, model, seed, pretrained=scfg.base.smoke.pretrained, log=log)
                for model, seed in experiment_runs(scfg)]
    test = {(model, seed): evaluate_test_run(scfg, model, seed, log=log) for model, seed in experiment_runs(scfg)}
    run_efficiency(scfg, log=log)
    report = build_report(scfg, log=log)
    if not report.test_complete:
        raise TrainingError("Smoke: laporan tidak melihat hasil test lengkap")
    return SmokeResult(config=scfg, train=outcomes, test=test, report=report)
