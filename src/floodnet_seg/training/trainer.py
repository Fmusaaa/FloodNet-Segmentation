"""Melatih satu run (model x seed) yang tahan terputus (PRD §7.1, §7.3).

Satu epoch = model melihat setiap foto latih sekali (dalam bentuk potongan acak
512x512 yang diaugmentasi). Setelah tiap epoch:
1. model dinilai pada SELURUH foto val (citra utuh) -> mIoU val;
2. bila mIoU val lebih baik dari sebelumnya -> bobot disimpan sebagai ``best.pt``;
3. keadaan lengkap (bobot, optimizer, jadwal lr, pembangkit acak) disimpan ke
   ``last.pt``, sehingga bila listrik/terminal mati, run dilanjutkan dari epoch itu;
4. bila ``patience`` epoch berturut-turut tidak membaik -> berhenti (early stopping).

Hanya data val yang dipakai untuk memilih epoch terbaik (aturan keras #2).
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.dataset import EpochSampler, make_dataset
from floodnet_seg.data.loader import BatchLoader
from floodnet_seg.data.transforms import Normalizer, TrainTransform
from floodnet_seg.evaluation.metrics import group_miou, metrics_from_confusion
from floodnet_seg.models.factory import build_model, count_parameters
from floodnet_seg.models.losses import CeDiceLoss
from floodnet_seg.training.predict import FLOODED_GROUP, autocast, evaluate_loader, make_eval_loader
from floodnet_seg.training.runs import (
    STATUS_TRAINED,
    STATUS_TRAINING,
    RunPaths,
    TrainingError,
    read_json,
    run_fingerprint,
    run_paths,
    write_json_atomic,
)
from floodnet_seg.utils.runtime import git_commit, rng_state, seed_everything, select_device, set_rng_state, system_info

HISTORY_COLUMNS = ["epoch", "lr", "train_loss", "train_ce", "train_dice", "val_loss", "val_miou", "val_mdice",
                   "val_pixel_acc", "val_mean_class_acc", "val_flooded_miou", "epoch_seconds", "improved"]
STOP_EARLY = "early_stopping"
STOP_MAX_EPOCHS = "max_epochs"


class WarmupCosine:
    """Pengali lr per langkah: naik linear selama warmup, lalu turun mengikuti kurva cosinus ke 0.

    Berupa kelas (bukan fungsi) agar keadaannya ikut tersimpan di checkpoint.
    """

    def __init__(self, warmup_steps: int, total_steps: int) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass
class TrainState:
    epoch: int = 0                 # epoch terakhir yang SELESAI (1-based)
    best_miou: float = -math.inf
    best_epoch: int = 0
    since_best: int = 0            # epoch berturut-turut tanpa perbaikan
    train_seconds: float = 0.0


@dataclass(frozen=True)
class TrainOutcome:
    model: str
    seed: int
    status: str                    # trained / training (bila dihentikan oleh epoch_limit)
    skipped: bool
    epochs_done: int
    best_epoch: int
    best_val_miou: float
    stop_reason: str | None


def _save_atomic(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _read_history(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _console(msg: str) -> None:
    print(msg, flush=True)


def _make_train_loader(cfg: ProjectConfig, seed: int, device: torch.device) -> BatchLoader:
    pp, tr, ld = cfg.base.preprocess, cfg.base.train, cfg.base.loader
    transform = TrainTransform(cfg.base.augment, tr.crop_size, cfg.base.dataset.ignore_index,
                               Normalizer(pp.normalize_mean, pp.normalize_std))
    dataset = make_dataset(cfg, "train", transform, seed)
    return BatchLoader(dataset, tr.batch_size, sampler=EpochSampler(len(dataset), seed),
                       drop_last=True,  # batch berisi 1 foto merusak BatchNorm di cabang pooling ASPP
                       workers=ld.train_workers, prefetch_per_worker=ld.prefetch_per_worker,
                       timeout_seconds=ld.timeout_seconds, pin_memory=device.type == "cuda")


def train_run(cfg: ProjectConfig, model_name: str, seed: int, *, pretrained: bool = True,
              device: torch.device | None = None, epoch_limit: int | None = None,
              log: Callable[[str], None] = _console) -> TrainOutcome:
    """Latih (atau lanjutkan) satu run sampai early stopping / epoch maksimum.

    Args:
        cfg: konfigurasi proyek (ID kelas harus terverifikasi).
        model_name: nama model di ``configs/models/``.
        seed: seed run.
        pretrained: pakai bobot encoder ImageNet (``False`` untuk smoke test/pytest).
        device: perangkat; bawaan GPU bila ada.
        epoch_limit: berhenti SEMENTARA setelah epoch ini (run tetap bisa dilanjutkan);
            untuk mengukur waktu per epoch dan menguji fitur lanjut-run.
        log: fungsi pencetak pesan.
    """
    cfg.classes.require_verified()
    paths = run_paths(cfg, model_name, seed)
    tag = f"{cfg.model(model_name).id} {model_name} seed {seed}"
    info = read_json(paths.info)
    if info is not None and info.get("status") == STATUS_TRAINED:
        log(f"{tag}: sudah selesai dilatih (epoch terbaik {info['best_epoch']}), dilewati.")
        return TrainOutcome(model_name, seed, STATUS_TRAINED, True, info["epochs_done"], info["best_epoch"],
                            info["best_val_miou"], info.get("stop_reason"))

    tr = cfg.base.train
    device = device or select_device()
    use_amp = tr.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = tr.cudnn_benchmark
    fingerprint = run_fingerprint(cfg, model_name, seed, pretrained)

    seed_everything(seed)
    train_loader = _make_train_loader(cfg, seed, device)
    val_loader = make_eval_loader(cfg, "val", device)
    try:
        return _train_loop(cfg, model_name, seed, tag, info, paths, device, use_amp, pretrained, fingerprint,
                           train_loader, val_loader, epoch_limit, log)
    finally:
        train_loader.close()
        val_loader.close()


def _train_loop(cfg: ProjectConfig, model_name: str, seed: int, tag: str, info: dict[str, Any] | None,
                paths: RunPaths, device: torch.device, use_amp: bool, pretrained: bool,
                fingerprint: dict[str, Any], train_loader: BatchLoader, val_loader: BatchLoader,
                epoch_limit: int | None, log: Callable[[str], None]) -> TrainOutcome:
    tr = cfg.base.train
    num_classes, ignore_index = cfg.classes.num_classes, cfg.base.dataset.ignore_index
    flooded_ids = cfg.classes.ids_in_group(FLOODED_GROUP)
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise TrainingError("Data latih lebih sedikit dari satu batch.")

    model = build_model(cfg.model(model_name), num_classes, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr.optimizer.lr, weight_decay=tr.optimizer.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, WarmupCosine(tr.scheduler.warmup_epochs * steps_per_epoch, tr.max_epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = CeDiceLoss(num_classes, ignore_index, tr.loss.ce_weight, tr.loss.dice_weight, tr.loss.dice_smooth)

    paths.root.mkdir(parents=True, exist_ok=True)
    state = TrainState()
    history: list[dict[str, Any]] = []
    if paths.last.is_file():
        ckpt = torch.load(paths.last, map_location=device, weights_only=False)
        if ckpt["fingerprint"]["sha256"] != fingerprint["sha256"]:
            raise TrainingError(
                f"{tag}: konfigurasi/daftar split berubah sejak run ini dimulai. Run lama tidak dilanjutkan; "
                f"kembalikan konfigurasi, atau hapus folder {paths.root} untuk memulai ulang.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        state = TrainState(**ckpt["state"])
        set_rng_state(ckpt["rng"])
        history = [row for row in _read_history(paths.history) if int(row["epoch"]) <= state.epoch]
        _repair_best(paths, state, model, fingerprint)
        log(f"{tag}: melanjutkan dari epoch {state.epoch} (terbaik {state.best_miou:.4f} @ epoch {state.best_epoch})")
    else:
        for stale in (paths.history, paths.best):  # sisa run yang terputus sebelum epoch pertama selesai
            stale.unlink(missing_ok=True)

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    info = info or {"started": now}
    info.update({
        "model": model_name, "model_id": cfg.model(model_name).id, "seed": seed, "status": STATUS_TRAINING,
        "pretrained": pretrained, "config_hash": cfg.config_hash, "fingerprint": fingerprint,
        "git": git_commit(cfg.root), "system": system_info(device), "amp": use_amp,
        "n_parameters": count_parameters(model), "steps_per_epoch": steps_per_epoch,
        "batch_size": tr.batch_size, "max_epochs": tr.max_epochs, "resumed_at": now if state.epoch else None,
        "train_settings": asdict(tr),
    })
    write_json_atomic(paths.info, info)

    show_bar = sys.stderr.isatty()
    stop_reason: str | None = None
    for epoch in range(state.epoch + 1, tr.max_epochs + 1):
        if epoch_limit is not None and epoch > epoch_limit:
            break
        start = time.perf_counter()
        train_loader.set_epoch(epoch)
        model.train()
        sums = torch.zeros(3, device=device)  # loss, ce, dice
        bar = tqdm(train_loader, total=steps_per_epoch, disable=not show_bar, leave=False,
                   desc=f"{tag} epoch {epoch}", unit="batch")
        for images, masks, _ in bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with autocast(device, use_amp):
                logits = model(images)
            loss, parts = criterion(logits, masks)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            sums += torch.stack([loss.detach(), parts["ce"], parts["dice"]])
        train_loss, train_ce, train_dice = (sums / steps_per_epoch).tolist()
        if not math.isfinite(train_loss):
            raise TrainingError(f"{tag}: loss latih tidak terhingga/NaN di epoch {epoch}. Run dihentikan.")

        val = evaluate_loader(model, val_loader, device, num_classes, ignore_index, use_amp, criterion=criterion)
        vm = metrics_from_confusion(val.confusion)
        improved = vm.miou > state.best_miou
        if improved:
            state.best_miou, state.best_epoch, state.since_best = vm.miou, epoch, 0
        else:
            state.since_best += 1
        seconds = time.perf_counter() - start
        state.epoch = epoch
        state.train_seconds += seconds
        history.append({
            "epoch": epoch, "lr": f"{scheduler.get_last_lr()[0]:.6e}", "train_loss": f"{train_loss:.6f}",
            "train_ce": f"{train_ce:.6f}", "train_dice": f"{train_dice:.6f}", "val_loss": f"{val.loss:.6f}",
            "val_miou": f"{vm.miou:.6f}", "val_mdice": f"{vm.mdice:.6f}", "val_pixel_acc": f"{vm.pixel_acc:.6f}",
            "val_mean_class_acc": f"{vm.mean_class_acc:.6f}",
            "val_flooded_miou": f"{group_miou(vm, flooded_ids):.6f}",
            "epoch_seconds": f"{seconds:.1f}", "improved": int(improved),
        })
        _write_history(paths.history, history)
        # Urutan penting: last.pt dulu, lalu best.pt (lihat _repair_best untuk kasus terputus di antaranya).
        _save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                      "state": asdict(state), "rng": rng_state(), "fingerprint": fingerprint}, paths.last)
        if improved:
            _save_best(paths, model.state_dict(), epoch, vm.miou, fingerprint)
        info.update({"epochs_done": epoch, "best_epoch": state.best_epoch, "best_val_miou": state.best_miou,
                     "train_seconds": round(state.train_seconds, 1),
                     "updated": datetime.now().astimezone().isoformat(timespec="seconds")})
        write_json_atomic(paths.info, info)
        log(f"{tag} | epoch {epoch}/{tr.max_epochs} | loss {train_loss:.4f} | val mIoU {vm.miou:.4f} "
            f"(terbaik {state.best_miou:.4f} @ {state.best_epoch}) | {seconds:.0f} dtk")
        if state.since_best >= tr.early_stopping.patience:
            stop_reason = STOP_EARLY
            break
    else:
        stop_reason = STOP_MAX_EPOCHS

    if stop_reason is None:  # dihentikan sementara oleh epoch_limit
        log(f"{tag}: berhenti sementara setelah epoch {state.epoch}; jalankan ulang perintah yang sama untuk melanjutkan.")
        return TrainOutcome(model_name, seed, STATUS_TRAINING, False, state.epoch, state.best_epoch,
                            state.best_miou, None)

    info.update({"status": STATUS_TRAINED, "stop_reason": stop_reason, "stop_epoch": state.epoch,
                 "finished": datetime.now().astimezone().isoformat(timespec="seconds")})
    write_json_atomic(paths.info, info)
    if not tr.keep_last_checkpoint:
        paths.last.unlink(missing_ok=True)
    reason = "early stopping" if stop_reason == STOP_EARLY else "epoch maksimum"
    log(f"{tag}: selesai ({reason}) di epoch {state.epoch}; terbaik epoch {state.best_epoch}, "
        f"val mIoU {state.best_miou:.4f}, {state.train_seconds / 60:.1f} menit")
    return TrainOutcome(model_name, seed, STATUS_TRAINED, False, state.epoch, state.best_epoch, state.best_miou,
                        stop_reason)


def _save_best(paths: RunPaths, weights: dict[str, Any], epoch: int, val_miou: float,
               fingerprint: dict[str, Any]) -> None:
    _save_atomic({"model": weights, "epoch": epoch, "val_miou": val_miou, "fingerprint": fingerprint}, paths.best)


def _repair_best(paths: RunPaths, state: TrainState, model: torch.nn.Module, fingerprint: dict[str, Any]) -> None:
    """Pastikan best.pt cocok dengan last.pt setelah run terputus.

    last.pt disimpan sebelum best.pt. Bila proses mati di antara keduanya, last.pt sudah
    mencatat epoch terbaik baru padahal best.pt masih yang lama. Karena pada saat itu
    bobot terbaik = bobot di last.pt, best.pt cukup ditulis ulang dari model yang dimuat.
    """
    best_epoch = None
    if paths.best.is_file():
        best_epoch = torch.load(paths.best, map_location="cpu", weights_only=False)["epoch"]
    if best_epoch == state.best_epoch:
        return
    if state.best_epoch == state.epoch:
        _save_best(paths, model.state_dict(), state.epoch, state.best_miou, fingerprint)
        return
    raise TrainingError(f"best.pt (epoch {best_epoch}) tidak cocok dengan last.pt (terbaik epoch {state.best_epoch}) "
                        f"di {paths.root}. Hapus folder run ini untuk memulai ulang.")


def history_frame(paths: RunPaths) -> list[dict[str, float]]:
    """Riwayat epoch sebagai angka (untuk laporan)."""
    return [{k: float(v) for k, v in row.items()} for row in _read_history(paths.history)]


__all__ = ["TrainOutcome", "WarmupCosine", "history_frame", "train_run"]
