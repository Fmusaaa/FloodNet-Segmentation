"""Evaluasi model pada citra utuh: dipakai untuk val (tiap epoch) dan test (sekali di akhir).

Test hanya dievaluasi dengan ``best.pt`` (dipilih dari val) dan hasilnya tidak
dipakai untuk memilih apa pun (aturan keras #2).
"""

from __future__ import annotations

import contextlib
import csv
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np
import torch
from torch import nn

from floodnet_seg.config import ProjectConfig
from floodnet_seg.data.dataset import make_dataset
from floodnet_seg.data.loader import BatchLoader
from floodnet_seg.data.transforms import EvalTransform, Normalizer
from floodnet_seg.evaluation.metrics import confusion_matrix, group_miou, metrics_from_confusion
from floodnet_seg.models.factory import build_model
from floodnet_seg.models.losses import CeDiceLoss
from floodnet_seg.training.runs import (
    STATUS_TRAINED,
    TrainingError,
    read_json,
    run_paths,
    write_json_atomic,
)
from floodnet_seg.utils.runtime import select_device

TEST_SPLIT = "test"
FLOODED_GROUP = "flooded"


@dataclass
class EvalResult:
    confusion: np.ndarray                  # C x C gabungan
    per_image: np.ndarray | None           # N x C x C (bila diminta)
    indices: list[int]                     # urutan indeks dataset untuk per_image
    loss: float | None                     # rerata loss per foto (bila criterion diberikan)


def autocast(device: torch.device, enabled: bool) -> contextlib.AbstractContextManager[object]:
    """float16 otomatis hanya di CUDA; selain itu tanpa perubahan."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: BatchLoader, device: torch.device, num_classes: int,
                    ignore_index: int, use_amp: bool, criterion: CeDiceLoss | None = None,
                    keep_per_image: bool = False,
                    on_prediction: Callable[[int, np.ndarray], None] | None = None) -> EvalResult:
    """Prediksi semua citra di ``loader`` dan kumpulkan confusion matrix (dan loss bila diminta)."""
    model.eval()
    total = torch.zeros((num_classes, num_classes), dtype=torch.int64, device="cpu")
    per_image: list[np.ndarray] = []
    order: list[int] = []
    loss_sum, n_images = 0.0, 0
    for images, masks, indices in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with autocast(device, use_amp):
            logits = model(images)
        if criterion is not None:
            loss, _ = criterion(logits, masks)
            loss_sum += float(loss) * images.shape[0]
        pred = logits.argmax(dim=1)
        for i in range(images.shape[0]):
            cm = confusion_matrix(masks[i], pred[i], num_classes, ignore_index).cpu()
            total += cm
            if keep_per_image:
                per_image.append(cm.numpy())
                order.append(int(indices[i]))
            if on_prediction is not None:
                on_prediction(int(indices[i]), pred[i].to(torch.uint8).cpu().numpy())
        n_images += images.shape[0]
    return EvalResult(
        confusion=total.numpy(),
        per_image=np.stack(per_image) if keep_per_image and per_image else None,
        indices=order,
        loss=loss_sum / n_images if criterion is not None and n_images else None,
    )


def make_eval_loader(cfg: ProjectConfig, split: str, device: torch.device) -> BatchLoader:
    """Pemuat citra utuh tanpa augmentasi, urutan tetap. Tutup dengan ``close()`` setelah dipakai."""
    pp, ld = cfg.base.preprocess, cfg.base.loader
    dataset = make_dataset(cfg, split, EvalTransform(Normalizer(pp.normalize_mean, pp.normalize_std)))
    return BatchLoader(dataset, cfg.base.evaluate.batch_size, workers=ld.eval_workers,
                       prefetch_per_worker=ld.prefetch_per_worker, timeout_seconds=ld.timeout_seconds,
                       pin_memory=device.type == "cuda")


def _fmt(value: float) -> str:
    return "" if np.isnan(value) else f"{value:.6f}"


def evaluate_test_run(cfg: ProjectConfig, model_name: str, seed: int, device: torch.device | None = None,
                      log: Callable[[str], None] = print) -> dict[str, float]:
    """Evaluasi ``best.pt`` satu run pada test (sekali); tulis semua berkas test_* dan prediksi.

    Run yang sudah punya ``test_metrics.csv`` dilewati (test tidak dihitung dua kali).

    Returns:
        metrik ringkas test.
    """
    paths = run_paths(cfg, model_name, seed)
    info = read_json(paths.info)
    if info is None or info.get("status") != STATUS_TRAINED or not paths.best.is_file():
        raise TrainingError(f"{model_name} seed {seed} belum selesai dilatih; test belum boleh dihitung.")
    if paths.test_metrics.is_file():
        log(f"{model_name} seed {seed}: test sudah dievaluasi, dilewati.")
        return dict(info.get("test", {}))

    device = device or select_device()
    num_classes = cfg.classes.num_classes
    ignore_index = cfg.base.dataset.ignore_index
    model = build_model(cfg.model(model_name), num_classes, pretrained=False)  # bobot diambil dari best.pt
    checkpoint = torch.load(paths.best, map_location="cpu", weights_only=False)
    if checkpoint["fingerprint"]["sha256"] != info["fingerprint"]["sha256"]:
        raise TrainingError(f"{paths.best} tidak cocok dengan run_info.json run ini.")
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    loader = make_eval_loader(cfg, TEST_SPLIT, device)
    stems = loader.dataset.stems
    paths.predictions.mkdir(parents=True, exist_ok=True)

    def save_prediction(index: int, pred: np.ndarray) -> None:
        cv2.imwrite(str(paths.predictions / f"{stems[index]}.png"), pred)

    log(f"{model_name} seed {seed}: evaluasi test ({len(stems)} foto) dengan best.pt (epoch {checkpoint['epoch']})")
    use_amp = cfg.base.train.amp and device.type == "cuda"
    with loader:
        result = evaluate_loader(model, loader, device, num_classes, ignore_index, use_amp,
                                 keep_per_image=True, on_prediction=save_prediction)
    metrics = metrics_from_confusion(result.confusion)
    flooded = group_miou(metrics, cfg.classes.ids_in_group(FLOODED_GROUP))
    image_stems = [stems[i] for i in result.indices]
    assert result.per_image is not None

    np.save(paths.test_confusion, result.confusion)
    np.savez_compressed(paths.test_confusion_per_image, confusion=result.per_image, stems=np.array(image_stems))
    with paths.test_per_image.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["stem", "miou", "pixel_acc"])
        for stem, cm in zip(image_stems, result.per_image):
            m = metrics_from_confusion(cm)
            writer.writerow([stem, _fmt(m.miou), _fmt(m.pixel_acc)])
    names = {c.id: c.name for c in cfg.classes.classes}
    with paths.test_class_metrics.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["class_id", "class_name", "iou", "dice", "recall", "precision", "gt_pixels"])
        for k in range(num_classes):
            writer.writerow([k, names[k], _fmt(metrics.iou[k]), _fmt(metrics.dice[k]), _fmt(metrics.recall[k]),
                             _fmt(metrics.precision[k]), int(metrics.gt_pixels[k])])
    summary = {
        "miou": metrics.miou,
        "mdice": metrics.mdice,
        "pixel_acc": metrics.pixel_acc,
        "mean_class_acc": metrics.mean_class_acc,
        "flooded_miou": flooded,
    }
    info["test"] = {**summary, "n_images": len(image_stems), "best_epoch": int(checkpoint["epoch"]),
                    "evaluated": datetime.now().astimezone().isoformat(timespec="seconds")}
    write_json_atomic(paths.info, info)
    # test_metrics.csv ditulis paling akhir: keberadaannya = evaluasi test run ini lengkap.
    tmp = paths.test_metrics.with_name(paths.test_metrics.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, _fmt(value)])
        writer.writerow(["n_images", len(image_stems)])
        writer.writerow(["best_epoch", int(checkpoint["epoch"])])
    tmp.replace(paths.test_metrics)
    log(f"{model_name} seed {seed}: test mIoU {metrics.miou:.4f}, mIoU tergenang {flooded:.4f}")
    return summary
