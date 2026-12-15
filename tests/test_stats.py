"""Tes statistik F4 (PRD §9.2, §11.1): dibandingkan dengan hitungan tangan dan SciPy."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.stats as sps

from floodnet_seg.evaluation.metrics import metrics_from_confusion
from floodnet_seg.evaluation.stats import (
    bootstrap_class_iou,
    bootstrap_counts,
    holm,
    iou_from_confusions,
    percentile_ci,
    per_image_miou,
    rank_biserial,
    seed_mean_miou,
    wilcoxon_paired,
)


def test_holm_hand_examples() -> None:
    # Urut: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> maks kumulatif 0.03, 0.06, 0.06.
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.04, 0.001, 0.2]) == pytest.approx([0.08, 0.003, 0.2])
    assert holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])  # dibatasi 1
    assert holm([]).size == 0


def test_rank_biserial_hand_example() -> None:
    # |d| = 1, 2, 3, 0.5 -> peringkat 2, 3, 4, 1; positif 9, negatif 1, total 10.
    assert rank_biserial(np.array([1.0, 2.0, 3.0, -0.5])) == pytest.approx(0.8)
    assert rank_biserial(np.array([0.0, 0.0])) == 0.0
    assert rank_biserial(np.array([-1.0, -2.0])) == pytest.approx(-1.0)


def test_wilcoxon_exact_hand_example() -> None:
    a = np.zeros(5)
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    res = wilcoxon_paired(a, b)
    # Semua 5 selisih positif tanpa kembar: W = 0, p eksak dua sisi = 2 / 2^5.
    assert res.method == "exact"
    assert res.statistic == 0.0
    assert res.pvalue == pytest.approx(2 / 32)
    assert (res.wins_b, res.wins_a, res.ties) == (5, 0, 0)
    assert res.rank_biserial == pytest.approx(1.0)


def test_wilcoxon_matches_scipy_and_drops_zeros() -> None:
    rng = np.random.default_rng(0)
    a = rng.uniform(size=80)
    b = a + rng.normal(0.02, 0.05, size=80)
    b[:3] = a[:3]  # tiga seri dibuang
    res = wilcoxon_paired(a, b)
    ref = sps.wilcoxon((b - a)[3:], alternative="two-sided", method="approx")
    assert res.method == "approx"  # > 50 pasangan
    assert res.n == 80 and res.n_nonzero == 77 and res.ties == 3
    assert res.pvalue == pytest.approx(ref.pvalue)
    assert res.statistic == pytest.approx(ref.statistic)


def test_wilcoxon_all_equal_and_bad_input() -> None:
    res = wilcoxon_paired(np.ones(4), np.ones(4))
    assert res.pvalue == 1.0 and math.isnan(res.statistic)
    with pytest.raises(ValueError):
        wilcoxon_paired(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        wilcoxon_paired(np.array([1.0, np.nan]), np.ones(2))


def test_iou_from_confusions_hand_and_absent_class() -> None:
    cm = np.array([[3, 1, 0], [2, 4, 0], [0, 0, 0]])
    iou = iou_from_confusions(cm)
    assert iou[0] == pytest.approx(3 / 6)
    assert iou[1] == pytest.approx(4 / 7)
    assert math.isnan(iou[2])  # kelas tidak ada di label maupun tebakan
    assert np.allclose(iou[:2], metrics_from_confusion(cm).iou[:2])
    assert per_image_miou(cm[None])[0] == pytest.approx((0.5 + 4 / 7) / 2)


def test_bootstrap_counts_and_identity() -> None:
    rng = np.random.default_rng(1)
    counts = bootstrap_counts(6, 50, rng)
    assert counts.shape == (50, 6) and (counts.sum(axis=1) == 6).all()
    cms = rng.integers(0, 20, size=(6, 3, 3))
    # Bobot semua 1 = data asli: IoU bootstrap = IoU confusion gabungan.
    boot = bootstrap_class_iou([cms, cms], np.ones((1, 6), dtype=np.int64))
    assert boot.shape == (1, 2, 3)
    assert np.allclose(boot[0, 0], iou_from_confusions(cms.sum(axis=0)))
    assert np.allclose(seed_mean_miou(boot), np.nanmean(iou_from_confusions(cms.sum(axis=0))))


def test_percentile_ci() -> None:
    lo, hi = percentile_ci(np.arange(1001, dtype=float), 0.05)
    assert lo == pytest.approx(25.0) and hi == pytest.approx(975.0)
