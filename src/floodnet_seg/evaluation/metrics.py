"""Metrik segmentasi dari confusion matrix (PRD §9.1).

Confusion matrix ``cm`` berukuran C x C: ``cm[g, p]`` = banyaknya piksel ber-label
kelas ``g`` (ground truth, BARIS) yang diprediksi sebagai kelas ``p`` (KOLOM).
Semua metrik dihitung dari matriks ini, jadi cukup menjumlahkan matriks seluruh
foto test lalu menghitung metrik sekali ("confusion matrix gabungan").

Untuk kelas k:
    TP = cm[k, k]                  benar diprediksi k
    FP = jumlah kolom k - TP       diprediksi k padahal bukan
    FN = jumlah baris k - TP       sebenarnya k tapi diprediksi lain
    IoU  = TP / (TP + FP + FN)
    Dice = 2 TP / (2 TP + FP + FN)
Kelas yang tidak muncul di label maupun prediksi menghasilkan NaN dan tidak ikut
dirata-rata (``nanmean``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # PyTorch hanya dibutuhkan confusion_matrix(); laporan & statistik cukup NumPy
    import torch


@dataclass(frozen=True)
class SegMetrics:
    """Metrik ringkas + per kelas (array berindeks ID kelas)."""

    miou: float
    mdice: float
    pixel_acc: float
    mean_class_acc: float
    iou: np.ndarray        # per kelas
    dice: np.ndarray
    recall: np.ndarray     # = akurasi per kelas
    precision: np.ndarray
    gt_pixels: np.ndarray  # piksel label per kelas


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = num.astype(np.float64), den.astype(np.float64)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _nanmean(values: np.ndarray) -> float:
    finite = values[~np.isnan(values)]
    return float(finite.mean()) if finite.size else float("nan")


def metrics_from_confusion(cm: np.ndarray) -> SegMetrics:
    """Hitung semua metrik PRD §9.1 dari satu confusion matrix (baris = label, kolom = prediksi)."""
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm)
    gt = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    fp, fn = pred - tp, gt - tp
    iou = _safe_div(tp, tp + fp + fn)
    dice = _safe_div(2 * tp, 2 * tp + fp + fn)
    recall = _safe_div(tp, gt)
    precision = _safe_div(tp, pred)
    total = cm.sum()
    return SegMetrics(
        miou=_nanmean(iou),
        mdice=_nanmean(dice),
        pixel_acc=float(tp.sum() / total) if total else float("nan"),
        mean_class_acc=_nanmean(recall),
        iou=iou,
        dice=dice,
        recall=recall,
        precision=precision,
        gt_pixels=gt,
    )


def group_miou(metrics: SegMetrics, class_ids: tuple[int, ...]) -> float:
    """Rerata IoU sekelompok kelas, mis. kelompok "tergenang" (Building/Road Flooded)."""
    return _nanmean(metrics.iou[list(class_ids)])


def per_image_miou(cm: np.ndarray) -> float:
    """mIoU satu foto: rerata IoU kelas yang muncul di label ATAU prediksi foto itu (PRD §9.1)."""
    return metrics_from_confusion(cm).miou


def confusion_matrix(target: torch.Tensor, pred: torch.Tensor, num_classes: int,
                     ignore_index: int) -> torch.Tensor:
    """Confusion matrix (C x C, int64) dari label & prediksi berbentuk sama; piksel ignore dibuang.

    Dihitung di perangkat yang sama dengan tensor masukan (GPU bila ada) agar cepat.
    """
    import torch

    valid = target != ignore_index
    index = target[valid].long() * num_classes + pred[valid].long()
    if index.device.type == "mps":  # bincount belum tentu tersedia di Apple MPS
        index = index.cpu()
    return torch.bincount(index, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def row_normalize(cm: np.ndarray) -> np.ndarray:
    """Normalisasi per baris: baris k = sebaran prediksi untuk piksel yang sebenarnya kelas k."""
    return _safe_div(cm, cm.sum(axis=1, keepdims=True).repeat(cm.shape[1], axis=1))
