"""Analisis angka untuk laporan (PRD §9): dari hasil mentah ke ringkasan, statistik, dan kasus khusus.

Modul ini hanya menghitung; penulisan tabel/grafik/teks ada di modul lain. Tanpa PyTorch.

Definisi yang dipakai:
- mIoU satu run = mIoU dari confusion matrix gabungan seluruh foto test (PRD §9.1).
- mIoU model = rerata mIoU tiga seed; sd = simpangan baku antar-seed (ddof = 1).
- CI 95% = bootstrap atas foto test (resampel foto yang sama untuk semua model & seed).
- Uji antar-model = Wilcoxon pada mIoU per foto (rerata seed per foto), dikoreksi Holm.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from floodnet_seg.config import ProjectConfig
from floodnet_seg.evaluation.metrics import group_miou, metrics_from_confusion
from floodnet_seg.evaluation.stats import (
    PairedTest,
    bootstrap_class_iou,
    bootstrap_counts,
    holm,
    iou_from_confusions,
    per_image_miou,
    percentile_ci,
    seed_mean_miou,
    wilcoxon_paired,
)
from floodnet_seg.reporting.results import ExperimentResults

FLOODED_GROUP = "flooded"
NON_FLOODED_GROUP = "non_flooded"
SMALL_OBJECT_GROUP = "small_object"
METRIC_KEYS = ("miou", "mdice", "pixel_acc", "mean_class_acc", "flooded_miou")

# Jenis perbandingan (PRD §8), ditentukan dari isi configs/models/*.yaml
KIND_MAIN = "main"          # dua model utama (beda decoder DAN encoder)
KIND_DECODER = "decoder"    # encoder sama -> efek decoder
KIND_ENCODER = "encoder"    # decoder sama -> efek encoder
KIND_OTHER = "other"


@dataclass(frozen=True)
class SeedSpread:
    values: tuple[float, ...]   # per seed, urut experiment.seeds
    mean: float
    sd: float                   # NaN bila hanya 1 seed


def spread(values: list[float]) -> SeedSpread:
    arr = np.asarray(values, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else float("nan")
    return SeedSpread(tuple(float(v) for v in arr), float(np.nanmean(arr)), sd)


@dataclass
class ModelSummary:
    name: str
    model_id: str
    display_name: str
    metrics: dict[str, SeedSpread]          # METRIC_KEYS
    miou_ci: tuple[float, float]
    class_iou: np.ndarray                   # S x C (per seed)
    class_iou_mean: np.ndarray              # C
    class_iou_sd: np.ndarray                # C
    class_iou_ci: np.ndarray                # 2 x C
    confusion: np.ndarray                   # C x C, jumlah semua seed
    seeds: list[int]
    image_miou_seed: np.ndarray             # S x N, mIoU per foto tiap seed
    image_miou: np.ndarray                  # N, rerata seed per foto
    image_confusion: np.ndarray             # N x C x C, jumlah semua seed


@dataclass
class ComparisonResult:
    model_a: str
    model_b: str
    kind: str
    miou_diff: float                        # mIoU(B) - mIoU(A), rerata seed
    miou_diff_ci: tuple[float, float]
    test: PairedTest                        # per foto, selisih B - A
    p_holm: float
    significant: bool
    class_diff: np.ndarray                  # C, IoU(B) - IoU(A)
    class_diff_ci: np.ndarray               # 2 x C


@dataclass(frozen=True)
class ConfusedPair:
    true_id: int
    pred_id: int
    share: float        # bagian piksel kelas sebenarnya yang ditebak sebagai pred_id
    pixels: int


@dataclass(frozen=True)
class FailureCase:
    stem: str
    miou: float                 # rerata seed
    dominant_id: int            # kelas terluas di label foto itu
    dominant_share: float
    pair_true: int              # pasangan tertukar terbesar di foto itu (label -> tebakan)
    pair_pred: int
    pair_share: float           # bagian piksel foto


@dataclass
class TestAnalysis:
    n_images: int
    stems: list[str]                        # urutan foto test (indeks image_miou / image_confusion)
    resamples: int
    alpha: float
    models: dict[str, ModelSummary]
    comparisons: list[ComparisonResult]
    boot_miou: dict[str, np.ndarray]        # B, mIoU model (rerata seed) tiap resampel
    boot_class: dict[str, np.ndarray]       # B x C, IoU per kelas (rerata seed) tiap resampel
    confused_pairs: dict[str, list[ConfusedPair]]
    flood_leak: dict[str, dict[str, float]]
    failure_cases: dict[str, list[FailureCase]]
    example_stems: list[str]
    class_rank: dict[str, list[int]]        # ID kelas dari IoU terendah ke tertinggi, per model


def comparison_kind(cfg: ProjectConfig, model_a: str, model_b: str) -> str:
    a, b = cfg.model(model_a), cfg.model(model_b)
    same_encoder, same_decoder = a.encoder_name == b.encoder_name, a.architecture == b.architecture
    if same_encoder and not same_decoder:
        return KIND_DECODER
    if same_decoder and not same_encoder:
        return KIND_ENCODER
    if not same_encoder and not same_decoder and a.role == b.role == "main":
        return KIND_MAIN
    return KIND_OTHER


def _nanmean_axis(values: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _nanstd_axis(values: np.ndarray, axis: int) -> np.ndarray:
    if values.shape[axis] < 2:
        return np.full(np.delete(values.shape, axis), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanstd(values, axis=axis, ddof=1)


def top_confused_pairs(cm: np.ndarray, n: int) -> list[ConfusedPair]:
    """Pasangan (label -> tebakan) dengan porsi salah terbesar terhadap piksel kelas label-nya."""
    cm = np.asarray(cm, dtype=np.float64)
    rows = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    np.fill_diagonal(share, 0.0)
    order = np.argsort(share, axis=None, kind="stable")[::-1][:n]
    pairs = []
    for flat in order:
        g, p = np.unravel_index(flat, cm.shape)
        if share[g, p] <= 0:
            break
        pairs.append(ConfusedPair(int(g), int(p), float(share[g, p]), int(cm[g, p])))
    return pairs


def group_leak(cm: np.ndarray, from_ids: tuple[int, ...], to_ids: tuple[int, ...]) -> float:
    """Bagian piksel berlabel kelompok ``from_ids`` yang ditebak sebagai kelompok ``to_ids``."""
    if not from_ids or not to_ids:
        return float("nan")
    total = cm[list(from_ids), :].sum()
    return float(cm[np.ix_(from_ids, to_ids)].sum() / total) if total else float("nan")


def failure_cases(summary: ModelSummary, stems: list[str], n: int) -> list[FailureCase]:
    """``n`` foto dengan mIoU per foto (rerata seed) terendah, plus petunjuk penyebabnya."""
    out = []
    for i in np.argsort(summary.image_miou, kind="stable")[:n]:
        cm = summary.image_confusion[i].astype(np.float64)
        total = cm.sum()
        gt = cm.sum(axis=1)
        off = cm.copy()
        np.fill_diagonal(off, 0.0)
        g, p = np.unravel_index(int(np.argmax(off)), off.shape)
        out.append(FailureCase(
            stem=stems[i], miou=float(summary.image_miou[i]), dominant_id=int(np.argmax(gt)),
            dominant_share=float(gt.max() / total) if total else float("nan"),
            pair_true=int(g), pair_pred=int(p), pair_share=float(off[g, p] / total) if total else float("nan"),
        ))
    return out


def pick_examples(image_scores: np.ndarray, stems: list[str], n: int) -> list[str]:
    """Pilih ``n`` foto merata di sepanjang peringkat skor (tanpa ujung terbaik/terburuk), bukan pilihan tangan."""
    order = np.argsort(image_scores, kind="stable")
    if len(order) <= n:
        return [stems[i] for i in order]
    positions = np.unique(np.round(np.linspace(0, len(order) - 1, n + 2)[1:-1]).astype(int))
    return [stems[order[p]] for p in positions]


def _model_summary(cfg: ProjectConfig, results: ExperimentResults, model: str,
                   boot_class_seeds: np.ndarray, alpha: float) -> ModelSummary:
    runs = [results.run(model, seed) for seed in results.seeds]
    flooded = cfg.classes.ids_in_group(FLOODED_GROUP)
    values: dict[str, list[float]] = {key: [] for key in METRIC_KEYS}
    for run in runs:
        assert run.test is not None
        m = metrics_from_confusion(run.test.confusion)
        values["miou"].append(m.miou)
        values["mdice"].append(m.mdice)
        values["pixel_acc"].append(m.pixel_acc)
        values["mean_class_acc"].append(m.mean_class_acc)
        values["flooded_miou"].append(group_miou(m, flooded))
    per_image = [run.test.per_image for run in runs]  # type: ignore[union-attr]
    class_iou = np.stack([iou_from_confusions(run.test.confusion) for run in runs])  # type: ignore[union-attr]
    mcfg = cfg.model(model)
    ci = percentile_ci(seed_mean_miou(boot_class_seeds), alpha)
    return ModelSummary(
        name=model, model_id=mcfg.id, display_name=mcfg.display_name,
        metrics={key: spread(v) for key, v in values.items()},
        miou_ci=(float(ci[0]), float(ci[1])),
        class_iou=class_iou, class_iou_mean=_nanmean_axis(class_iou, 0), class_iou_sd=_nanstd_axis(class_iou, 0),
        class_iou_ci=percentile_ci(_nanmean_axis(boot_class_seeds, 1), alpha),
        confusion=np.sum([run.test.confusion for run in runs], axis=0),  # type: ignore[union-attr]
        seeds=list(results.seeds),
        image_miou_seed=np.stack([per_image_miou(cms) for cms in per_image]),
        image_miou=np.mean([per_image_miou(cms) for cms in per_image], axis=0),
        image_confusion=np.sum(per_image, axis=0),
    )


def analyze_test(cfg: ProjectConfig, results: ExperimentResults) -> TestAnalysis:
    """Seluruh analisis test. Syarat: semua run dilatih dan dievaluasi (``results.test_complete``)."""
    if not results.test_complete or results.test_stems is None:
        raise ValueError("Analisis test butuh semua run selesai dievaluasi (`floodnet evaluate`).")
    st, rp = cfg.base.stats, cfg.base.report
    stems = results.test_stems
    rng = np.random.default_rng(st.bootstrap_seed)
    counts = bootstrap_counts(len(stems), st.bootstrap_resamples, rng)  # resampel SAMA untuk semua model

    models: dict[str, ModelSummary] = {}
    boot_miou: dict[str, np.ndarray] = {}
    boot_class: dict[str, np.ndarray] = {}
    for model in results.models:
        per_seed = [results.run(model, s).test.per_image for s in results.seeds]  # type: ignore[union-attr]
        b = bootstrap_class_iou(per_seed, counts)  # B x S x C
        models[model] = _model_summary(cfg, results, model, b, st.alpha)
        boot_miou[model] = seed_mean_miou(b)
        boot_class[model] = _nanmean_axis(b, 1)

    raw: list[tuple[str, str, PairedTest]] = []
    for a, b in st.comparisons:
        raw.append((a, b, wilcoxon_paired(models[a].image_miou, models[b].image_miou)))
    p_holm = holm([t.pvalue for _, _, t in raw])
    comparisons = []
    for (a, b, test), p_adj in zip(raw, p_holm):
        diff_boot = boot_miou[b] - boot_miou[a]
        ci = percentile_ci(diff_boot, st.alpha)
        comparisons.append(ComparisonResult(
            model_a=a, model_b=b, kind=comparison_kind(cfg, a, b),
            miou_diff=models[b].metrics["miou"].mean - models[a].metrics["miou"].mean,
            miou_diff_ci=(float(ci[0]), float(ci[1])), test=test, p_holm=float(p_adj),
            significant=bool(p_adj < st.alpha),
            class_diff=models[b].class_iou_mean - models[a].class_iou_mean,
            class_diff_ci=percentile_ci(boot_class[b] - boot_class[a], st.alpha),
        ))

    flooded = cfg.classes.ids_in_group(FLOODED_GROUP)
    non_flooded = cfg.classes.ids_in_group(NON_FLOODED_GROUP)
    overall = np.mean([m.image_miou for m in models.values()], axis=0)
    return TestAnalysis(
        n_images=len(stems), stems=list(stems), resamples=st.bootstrap_resamples, alpha=st.alpha, models=models,
        comparisons=comparisons, boot_miou=boot_miou, boot_class=boot_class,
        confused_pairs={k: top_confused_pairs(m.confusion, rp.n_confused_pairs) for k, m in models.items()},
        flood_leak={k: {"flooded_to_non_flooded": group_leak(m.confusion, flooded, non_flooded),
                        "non_flooded_to_flooded": group_leak(m.confusion, non_flooded, flooded)}
                    for k, m in models.items()},
        failure_cases={k: failure_cases(m, stems, rp.n_failure_cases) for k, m in models.items()},
        example_stems=pick_examples(overall, stems, rp.n_examples),
        class_rank={k: [int(i) for i in np.argsort(np.nan_to_num(m.class_iou_mean, nan=np.inf), kind="stable")]
                    for k, m in models.items()},
    )


def training_rows(cfg: ProjectConfig, results: ExperimentResults) -> list[dict[str, Any]]:
    """Ringkasan pelatihan per run (tanpa test): status, epoch, alasan berhenti, waktu latih."""
    rows = []
    for model, seed in [(m, s) for s in results.seeds for m in results.models]:
        run = results.runs.get((model, seed))
        if run is None:
            rows.append({"model": model, "model_id": cfg.model(model).id, "seed": seed, "status": "belum"})
            continue
        info = run.info
        epochs = int(info.get("epochs_done", 0))
        seconds = float(info.get("train_seconds", float("nan")))
        rows.append({
            "model": model, "model_id": cfg.model(model).id, "seed": seed,
            "status": "dievaluasi" if run.test is not None else ("dilatih" if run.trained else "berjalan/terputus"),
            "epochs_done": epochs, "best_epoch": info.get("best_epoch"),
            "best_val_miou": info.get("best_val_miou"), "stop_reason": info.get("stop_reason") or "",
            "train_hours": seconds / 3600, "seconds_per_epoch": seconds / epochs if epochs else float("nan"),
            "parameters": info.get("n_parameters"),
        })
    return rows
