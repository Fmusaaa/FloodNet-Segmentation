"""Statistik perbandingan model (PRD §9.2). Hanya NumPy/SciPy, tanpa PyTorch.

Gambaran sederhana:

- **Bootstrap atas foto test.** Ambil ulang N foto test secara acak *dengan pengembalian* (foto yang
  sama boleh terambil lebih dari sekali), hitung ulang mIoU gabungan, ulangi B kali. Sebaran B nilai itu
  menunjukkan seberapa besar mIoU bisa bergeser bila foto test-nya sedikit berbeda. Selang kepercayaan
  (CI) 95% = persentil 2,5% dan 97,5% sebaran itu. Semua model memakai resampel foto yang SAMA, sehingga
  selisih antar-model juga punya CI (bootstrap berpasangan).
- **Wilcoxon signed-rank.** Uji berpasangan: foto yang sama dinilai oleh dua model, lalu dilihat apakah
  selisih per foto cenderung positif atau negatif. Tidak menganggap selisihnya berdistribusi normal.
- **Holm.** Tiga perbandingan sekaligus memperbesar peluang "temuan palsu"; Holm menaikkan nilai p
  secara bertahap supaya peluang itu tetap <= alpha untuk ketiganya bersama.
- **Rank-biserial r.** Ukuran efek dari -1 sampai 1: proporsi peringkat selisih yang memihak model B
  dikurangi yang memihak model A. 0 = seimbang, 1 = semua foto memihak B.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

# Batas sampel SciPy untuk p-value eksak Wilcoxon (sama dengan aturan 'auto' SciPy); di atasnya pendekatan normal.
_WILCOXON_EXACT_MAX_N = 50


@dataclass(frozen=True)
class PairedTest:
    """Hasil uji Wilcoxon berpasangan; selisih = skor model B - skor model A (positif = B lebih baik)."""

    n: int                  # jumlah pasangan (foto)
    n_nonzero: int          # pasangan dengan selisih bukan nol (yang dipakai uji)
    statistic: float        # statistik W SciPy (jumlah peringkat sisi yang lebih kecil)
    pvalue: float           # dua sisi, sebelum koreksi
    method: str             # 'exact' atau 'approx' (pendekatan normal)
    rank_biserial: float    # ukuran efek r
    mean_diff: float
    median_diff: float
    wins_b: int             # foto dengan B > A
    wins_a: int             # foto dengan A > B
    ties: int               # foto dengan skor sama persis


def iou_from_confusions(cms: np.ndarray) -> np.ndarray:
    """IoU per kelas untuk tumpukan confusion matrix ``(..., C, C)`` -> ``(..., C)``.

    Sama dengan ``metrics_from_confusion(cm).iou`` tetapi sekaligus untuk banyak matriks. NaN bila kelas
    tidak muncul di label maupun prediksi.
    """
    cms = np.asarray(cms, dtype=np.float64)
    tp = np.diagonal(cms, axis1=-2, axis2=-1)
    den = cms.sum(axis=-1) + cms.sum(axis=-2) - tp
    out = np.full(tp.shape, np.nan)
    np.divide(tp, den, out=out, where=den > 0)
    return out


def nanmean_last(values: np.ndarray) -> np.ndarray:
    """Rerata sumbu terakhir tanpa NaN; baris yang seluruhnya NaN tetap NaN (tanpa peringatan)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=-1)


def per_image_miou(cms: np.ndarray) -> np.ndarray:
    """mIoU tiap foto dari confusion matrix per foto ``(N, C, C)`` -> ``(N,)`` (PRD §9.1)."""
    return nanmean_last(iou_from_confusions(cms))


def bootstrap_counts(n_items: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Matriks ``(B, N)``: berapa kali tiap foto terambil di tiap resampel bootstrap."""
    idx = rng.integers(0, n_items, size=(resamples, n_items))
    flat = (idx + np.arange(resamples)[:, None] * n_items).ravel()
    return np.bincount(flat, minlength=resamples * n_items).reshape(resamples, n_items)


def bootstrap_class_iou(per_image_cms: Sequence[np.ndarray], counts: np.ndarray) -> np.ndarray:
    """IoU per kelas tiap resampel, untuk tiap seed: ``(B, S, C)``.

    Args:
        per_image_cms: satu array ``(N, C, C)`` per seed, urutan foto SAMA di semua seed.
        counts: hasil :func:`bootstrap_counts`.
    """
    weights = counts.astype(np.float64)
    out = []
    for cms in per_image_cms:
        n, c, _ = cms.shape
        pooled = weights @ cms.reshape(n, c * c).astype(np.float64)  # confusion gabungan tiap resampel
        out.append(iou_from_confusions(pooled.reshape(-1, c, c)))
    return np.stack(out, axis=1)


def seed_mean_miou(class_iou: np.ndarray) -> np.ndarray:
    """mIoU model = rerata antar-seed dari mIoU tiap seed. ``(..., S, C)`` -> ``(...)``."""
    return nanmean_last(nanmean_last(class_iou))


def percentile_ci(samples: np.ndarray, alpha: float, axis: int = 0) -> np.ndarray:
    """Selang kepercayaan persentil (1 - alpha); hasil berbentuk ``(2, ...)`` = (bawah, atas)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=axis)


def rank_biserial(diff: np.ndarray) -> float:
    """Rank-biserial berpasangan: (jumlah peringkat selisih positif - negatif) / jumlah semua peringkat.

    Selisih nol dibuang (sama dengan uji Wilcoxon di :func:`wilcoxon_paired`); peringkat sama = rata-rata.
    """
    d = np.asarray(diff, dtype=np.float64)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def wilcoxon_paired(score_a: np.ndarray, score_b: np.ndarray) -> PairedTest:
    """Wilcoxon signed-rank dua sisi pada ``score_b - score_a`` (selisih nol dibuang, cara Wilcoxon).

    p-value eksak untuk <= 50 pasangan tanpa peringkat kembar; selain itu pendekatan normal SciPy
    (dengan koreksi peringkat kembar).
    """
    a = np.asarray(score_a, dtype=np.float64)
    b = np.asarray(score_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("score_a dan score_b harus vektor dengan panjang sama (foto yang sama)")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("skor per foto tidak boleh NaN")
    d = b - a
    nonzero = d[d != 0]
    common = dict(n=int(d.size), n_nonzero=int(nonzero.size), rank_biserial=rank_biserial(d),
                  mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                  wins_b=int((d > 0).sum()), wins_a=int((d < 0).sum()), ties=int((d == 0).sum()))
    if nonzero.size == 0:
        return PairedTest(statistic=float("nan"), pvalue=1.0, method="semua selisih nol", **common)
    has_ties = np.unique(np.abs(nonzero)).size < nonzero.size
    method = "exact" if nonzero.size <= _WILCOXON_EXACT_MAX_N and not has_ties else "approx"
    res = sps.wilcoxon(nonzero, alternative="two-sided", method=method)
    return PairedTest(statistic=float(res.statistic), pvalue=float(res.pvalue), method=method, **common)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Nilai p terkoreksi Holm (step-down), dalam urutan masukan; dibatasi maksimum 1.

    Urutkan p dari kecil ke besar, kalikan p ke-i dengan (m - i), lalu paksa tidak turun (maksimum kumulatif).
    Uji ke-i signifikan bila p terkoreksi < alpha.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted
