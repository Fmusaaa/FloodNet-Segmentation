"""Tes metrik (PRD §11.1 `test_metrics`) pada confusion matrix buatan tangan."""

from __future__ import annotations

import math

import numpy as np
import torch

from floodnet_seg.evaluation.metrics import (
    confusion_matrix,
    group_miou,
    metrics_from_confusion,
    per_image_miou,
    row_normalize,
)

# Baris = label, kolom = prediksi.
CM = np.array([
    [50, 10, 0],   # kelas 0: 60 piksel, 50 benar
    [5, 30, 5],    # kelas 1: 40 piksel, 30 benar
    [0, 0, 0],     # kelas 2: tidak ada di label ...
])
CM[2, 2] = 0


def test_hand_computed_metrics() -> None:
    cm = CM.copy()
    cm[0, 2] = 0
    m = metrics_from_confusion(cm)
    # kelas 0: TP 50, FP 5 (kolom), FN 10 -> IoU 50/65, Dice 100/115
    # kelas 1: TP 30, FP 10, FN 10 -> IoU 30/50, Dice 60/80
    # kelas 2: TP 0, FP 5 (kolom 2 dari baris 1), FN 0 -> IoU 0/5 = 0 (diprediksi padahal tidak ada)
    assert math.isclose(m.iou[0], 50 / 65)
    assert math.isclose(m.iou[1], 30 / 50)
    assert m.iou[2] == 0.0
    assert math.isclose(m.miou, (50 / 65 + 30 / 50 + 0) / 3)
    assert math.isclose(m.dice[0], 100 / 115)
    assert math.isclose(m.pixel_acc, 80 / 100)
    assert math.isclose(m.mean_class_acc, (50 / 60 + 30 / 40) / 2)  # kelas 2 tanpa label -> recall NaN, tidak dihitung
    assert np.isnan(m.recall[2])
    assert list(m.gt_pixels) == [60, 40, 0]


def test_absent_class_is_nan_and_excluded() -> None:
    cm = np.array([[10, 0, 0], [0, 5, 0], [0, 0, 0]])
    m = metrics_from_confusion(cm)
    assert np.isnan(m.iou[2])
    assert m.miou == 1.0
    assert per_image_miou(cm) == 1.0


def test_group_miou() -> None:
    m = metrics_from_confusion(np.array([[4, 0, 0], [0, 1, 1], [0, 1, 1]]))
    assert math.isclose(group_miou(m, (1, 2)), (1 / 3 + 1 / 3) / 2)
    assert group_miou(m, (0,)) == 1.0


def test_confusion_matrix_ignores_pixels() -> None:
    target = torch.tensor([[0, 1, 255], [2, 2, 1]])
    pred = torch.tensor([[0, 2, 1], [2, 0, 1]])
    cm = confusion_matrix(target, pred, num_classes=3, ignore_index=255).numpy()
    expected = np.array([[1, 0, 0], [0, 1, 1], [1, 0, 1]])
    np.testing.assert_array_equal(cm, expected)
    assert cm.sum() == 5


def test_row_normalize() -> None:
    norm = row_normalize(np.array([[3, 1], [0, 0]]))
    np.testing.assert_allclose(norm[0], [0.75, 0.25])
    assert np.isnan(norm[1]).all()
