"""Analisis eksploratif pasca-review (PRD §20 v2.0).

Semua fungsi di sini dibuat SETELAH hasil test terlihat. Mereka hanya membaca keluaran yang sudah ada (confusion
matrix per foto, prediksi PNG, checkpoint terbaik) dan tidak memilih apa pun: tidak ada epoch, hiperparameter,
atau ambang yang ditentukan dari data test. Hasilnya tidak mengubah keputusan PRD §17 maupun status H1-H5;
di naskah semuanya ditandai *exploratory / post hoc*.

Isi:
1. ``hierarchical_bootstrap``  — CI selisih mIoU bila seed juga diambil ulang (bukan hanya foto).
2. ``gt_only_sensitivity``     — uji per foto bila mIoU per foto hanya memakai kelas yang ada di label.
3. ``without_class``           — analisis tanpa Background: CI gabungan + Wilcoxon per foto.
4. ``leakage``                 — hampir-duplikat pHash test->latih dan frame bertetangga; uji diulang tanpa foto itu.
5. ``native_resolution``       — prediksi dinilai ulang terhadap mask resolusi asli.
6. ``aspp_tap_coverage`` / ``aspp_zeroed_val`` — cabang ASPP dengan dilasi terbesar.
7. ``latency_profile``         — latensi encoder vs model penuh.
8. ``data_facts`` / ``convergence`` — ukuran citra asli, foto ber-Background, kenaikan val di akhir latihan.
"""

from __future__ import annotations

import csv
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from floodnet_seg.config import ProjectConfig
from floodnet_seg.evaluation.stats import (
    bootstrap_class_iou,
    bootstrap_counts,
    holm,
    iou_from_confusions,
    nanmean_last,
    percentile_ci,
    per_image_miou,
    wilcoxon_paired,
)
from floodnet_seg.reporting.results import ExperimentResults
from floodnet_seg.training.runs import run_paths


@dataclass(frozen=True)
class ExploratoryConfig:
    output: Path
    summary: Path
    near_duplicate_hamming: tuple[int, ...]
    frame_adjacency: int
    native_workers: int
    small_classes: tuple[str, ...]
    aspp_models: tuple[str, ...]
    profile_repeats: int
    background_class: str


def load_exploratory_config(data: dict[str, Any], root: Path) -> ExploratoryConfig:
    return ExploratoryConfig(
        output=root / data["output"], summary=root / data["summary"],
        near_duplicate_hamming=tuple(int(v) for v in data["near_duplicate_hamming"]),
        frame_adjacency=int(data["frame_adjacency"]), native_workers=int(data["native_workers"]),
        small_classes=tuple(data["small_classes"]), aspp_models=tuple(data["aspp_models"]),
        profile_repeats=int(data["profile_repeats"]), background_class=str(data["background_class"]),
    )


# --------------------------------------------------------------------------- bantuan umum

def _ids(cfg: ProjectConfig) -> dict[str, str]:
    """Nama model -> kode singkat (M1, M2, M3)."""
    return {m: cfg.model(m).id for m in cfg.base.experiment.models}


def _comparisons(cfg: ProjectConfig) -> list[tuple[str, str]]:
    return [(a, b) for a, b in cfg.base.stats.comparisons]


def _label(cfg: ProjectConfig, a: str, b: str) -> str:
    ids = _ids(cfg)
    return f"{ids[b]}-{ids[a]}"


def _per_image(results: ExperimentResults, model: str) -> list[np.ndarray]:
    return [results.run(model, s).test.per_image for s in results.seeds]  # type: ignore[union-attr]


def _pooled_miou(cms: np.ndarray, classes: np.ndarray | None = None) -> float:
    iou = iou_from_confusions(cms.sum(0))
    return float(np.nanmean(iou if classes is None else iou[classes]))


def _paired_tests(cfg: ProjectConfig, scores: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Wilcoxon + Holm + rank-biserial + menang/kalah/seri untuk tiga perbandingan terencana."""
    comps = _comparisons(cfg)
    tests = [wilcoxon_paired(scores[a], scores[b]) for a, b in comps]
    p_holm = holm([t.pvalue for t in tests])
    out = {}
    for (a, b), t, ph in zip(comps, tests, p_holm):
        d = scores[b] - scores[a]
        out[_label(cfg, a, b)] = {"median_diff": float(np.median(d)), "p": t.pvalue, "p_holm": float(ph),
                                  "rank_biserial": t.rank_biserial, "wins_b": int((d > 0).sum()),
                                  "wins_a": int((d < 0).sum()), "ties": int((d == 0).sum())}
    return out


def _image_scores(results: ExperimentResults, models: Sequence[str], keep: np.ndarray | None = None,
                  classes: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """mIoU per foto (aturan PRD §9.1: kelas di label ATAU prediksi), dirata-rata atas seed."""
    out = {}
    for m in models:
        vals = []
        for cms in _per_image(results, m):
            cms = cms if keep is None else cms[keep]
            iou = iou_from_confusions(cms)
            vals.append(nanmean_last(iou if classes is None else iou[:, classes]))
        out[m] = np.mean(vals, axis=0)
    return out


def _bootstrap_diffs(cfg: ProjectConfig, results: ExperimentResults, keep: np.ndarray | None = None,
                     classes: np.ndarray | None = None) -> dict[str, dict[str, float]]:
    """Selisih mIoU gabungan (rerata seed) + CI bootstrap foto berpasangan, seperti analisis utama."""
    st = cfg.base.stats
    models = list(results.models)
    n = len(results.test_stems) if keep is None else int(keep.sum())  # type: ignore[arg-type]
    counts = bootstrap_counts(n, st.bootstrap_resamples, np.random.default_rng(st.bootstrap_seed))
    point, boot = {}, {}
    for m in models:
        cms = [c if keep is None else c[keep] for c in _per_image(results, m)]
        point[m] = float(np.mean([_pooled_miou(c, classes) for c in cms]))
        b = bootstrap_class_iou(cms, counts)                           # B x S x C
        boot[m] = nanmean_last(b if classes is None else b[..., classes]).mean(axis=1)
    out = {}
    for a, b in _comparisons(cfg):
        ci = percentile_ci(boot[b] - boot[a], st.alpha)
        out[_label(cfg, a, b)] = {"diff": point[b] - point[a], "ci_low": float(ci[0]), "ci_high": float(ci[1])}
    out["miou"] = {_ids(cfg)[m]: point[m] for m in models}            # type: ignore[assignment]
    return out


# --------------------------------------------------------------------------- 1. bootstrap hierarkis

def hierarchical_bootstrap(cfg: ProjectConfig, results: ExperimentResults) -> dict[str, Any]:
    """Ambil ulang foto (sama untuk semua model) DAN 3 seed tiap model secara independen (skema konservatif).

    Undian foto memakai pengacak & urutan yang sama dengan analisis utama, sehingga CI "hanya foto" persis T3.
    """
    st = cfg.base.stats
    models, seeds = list(results.models), list(results.seeds)
    n, s = len(results.test_stems), len(seeds)  # type: ignore[arg-type]
    rng = np.random.default_rng(st.bootstrap_seed)
    counts = bootstrap_counts(n, st.bootstrap_resamples, rng)
    per_seed = {m: nanmean_last(bootstrap_class_iou(_per_image(results, m), counts)) for m in models}  # B x S
    seed_idx = {m: rng.integers(0, s, size=(st.bootstrap_resamples, s)) for m in models}
    hier = {m: np.take_along_axis(per_seed[m], seed_idx[m], axis=1).mean(axis=1) for m in models}
    out: dict[str, Any] = {"n_seeds": s, "distinct_seed_multisets": _multisets(s)}
    for a, b in _comparisons(cfg):
        d = hier[b] - hier[a]
        ci = percentile_ci(d, st.alpha)
        out[_label(cfg, a, b)] = {"ci_low": float(ci[0]), "ci_high": float(ci[1]),
                                  "share_le_zero": float(np.mean(d <= 0))}
    ids = _ids(cfg)
    by_id = {ids[m]: hier[m] for m in models}
    dec, tot = by_id["M3"] - by_id["M1"], by_id["M2"] - by_id["M1"]
    ci = percentile_ci(dec / tot, st.alpha)
    out["decoder_share"] = {"ci_low": float(ci[0]), "ci_high": float(ci[1])}
    img = {ids[m]: per_seed[m].mean(axis=1) for m in models}
    ci = percentile_ci((img["M3"] - img["M1"]) / (img["M2"] - img["M1"]), st.alpha)
    out["decoder_share_image_only"] = {"ci_low": float(ci[0]), "ci_high": float(ci[1])}
    return out


def _multisets(s: int) -> int:
    """Banyaknya multiset berukuran s dari s seed (berapa kombinasi seed yang berbeda bisa terambil)."""
    from math import comb
    return comb(2 * s - 1, s)


# --------------------------------------------------------------------------- 2. aturan kelas per foto

def gt_only_sensitivity(cfg: ProjectConfig, results: ExperimentResults) -> dict[str, Any]:
    """Bandingkan aturan PRD §9.1 (kelas di label ATAU prediksi) dengan aturan "hanya kelas di label"."""
    models = list(results.models)
    gt_only = {}
    spurious = {}
    for m in models:
        vals, counts = [], []
        for cms in _per_image(results, m):
            iou = iou_from_confusions(cms)
            in_gt = cms.sum(axis=2) > 0
            vals.append(nanmean_last(np.where(in_gt, np.nan_to_num(iou), np.nan)))
            counts.append(int(((cms.sum(axis=1) > 0) & ~in_gt).any(axis=1).sum()))
        gt_only[m] = np.mean(vals, axis=0)
        spurious[_ids(cfg)[m]] = float(np.mean(counts))
    rule = _image_scores(results, models)
    ids = _ids(cfg)
    return {
        "tests": _paired_tests(cfg, gt_only),
        "mean_image_miou": {ids[m]: float(rule[m].mean()) for m in models},
        "mean_image_miou_gt_only": {ids[m]: float(gt_only[m].mean()) for m in models},
        "images_with_spurious_class": spurious,      # rerata atas seed: foto dengan >= 1 kelas diprediksi tapi absen
    }


# --------------------------------------------------------------------------- 3. tanpa satu kelas

def without_class(cfg: ProjectConfig, results: ExperimentResults, class_name: str) -> dict[str, Any]:
    drop = next(c.id for c in cfg.classes.classes if c.name == class_name)
    keep = np.array(sorted(c.id for c in cfg.classes.classes if c.id != drop))
    n_images = int((results.run(results.models[0], results.seeds[0]).test.per_image[:, drop, :].sum(axis=1) > 0).sum())  # type: ignore[union-attr]
    return {"pooled": _bootstrap_diffs(cfg, results, classes=keep),
            "tests": _paired_tests(cfg, _image_scores(results, results.models, classes=keep)),
            "n_test_images_with_class": n_images}


# --------------------------------------------------------------------------- 4. kebocoran

def _hashes(cfg: ProjectConfig) -> dict[str, dict[str, int]]:
    path = cfg.base.paths.data_report_dir / "integrity.csv"
    out: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["phash"]:
                out.setdefault(row["split"], {})[row["stem"]] = int(row["phash"], 16)
    return out


def leakage(cfg: ProjectConfig, results: ExperimentResults, ex: ExploratoryConfig) -> dict[str, Any]:
    hashes = _hashes(cfg)
    train = np.array(list(hashes["train"].values()), dtype=np.uint64)
    stems = list(results.test_stems)  # type: ignore[arg-type]
    nearest = np.array([min(int(v).bit_count() for v in (train ^ np.uint64(hashes["test"][s]))) for s in stems])
    train_frames = {int(s) for s in hashes["train"]}
    adjacent = np.array([any(abs(int(s) - t) <= ex.frame_adjacency for t in train_frames) for s in stems])
    out: dict[str, Any] = {"hash_bits": cfg.base.check.phash_hash_size ** 2, "n_test": len(stems),
                           "nearest_min": int(nearest.min()), "nearest_median": float(np.median(nearest)),
                           "n_adjacent": int(adjacent.sum()), "frame_adjacency": ex.frame_adjacency, "thresholds": {}}
    for i, thr in enumerate(ex.near_duplicate_hamming, start=1):
        keep = nearest > thr
        out["thresholds"][f"t{i}"] = {"bits": thr, "n_removed": int((~keep).sum()), "n_kept": int(keep.sum()),
                                       "pooled": _bootstrap_diffs(cfg, results, keep=keep),
                                       "tests": _paired_tests(cfg, _image_scores(results, results.models, keep))}
    scores = _image_scores(results, results.models)
    ids = _ids(cfg)
    out["mean_image_miou_adjacent"] = {ids[m]: float(scores[m][adjacent].mean()) for m in results.models}
    out["mean_image_miou_not_adjacent"] = {ids[m]: float(scores[m][~adjacent].mean()) for m in results.models}
    keep = ~adjacent
    out["not_adjacent"] = {"n_kept": int(keep.sum()), "pooled": _bootstrap_diffs(cfg, results, keep=keep),
                           "tests": _paired_tests(cfg, _image_scores(results, results.models, keep))}
    return out


# --------------------------------------------------------------------------- 5. resolusi asli

def _confusion(gt: np.ndarray, pred: np.ndarray, c: int) -> np.ndarray:
    return np.bincount(gt.astype(np.int64).ravel() * c + pred.astype(np.int64).ravel(),
                       minlength=c * c).reshape(c, c)


def _native_one(args: tuple[Path, Path, list[Path], int, int]) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    raw_mask, cache_mask, preds, c, ignore = args
    cv2.setNumThreads(1)
    nat = cv2.imread(str(raw_mask), cv2.IMREAD_UNCHANGED)
    cac = cv2.imread(str(cache_mask), cv2.IMREAD_UNCHANGED)
    h, w = nat.shape[:2]
    valid = nat != ignore
    up = cv2.resize(cac, (w, h), interpolation=cv2.INTER_NEAREST)
    gt_cm = _confusion(nat[valid], up[valid], c)
    cms = []
    for p in preds:
        pr = cv2.resize(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), (w, h), interpolation=cv2.INTER_NEAREST)
        cms.append(_confusion(nat[valid], pr[valid], c))
    return gt_cm, np.stack(cms), (w, h)


def native_resolution(cfg: ProjectConfig, results: ExperimentResults, ex: ExploratoryConfig) -> dict[str, Any]:
    """Prediksi 1024x768 tersimpan di-upsample nearest ke ukuran mask asli, lalu dinilai ulang (tanpa inferensi)."""
    paths = cfg.base.paths
    c, ignore = cfg.classes.num_classes, cfg.base.dataset.ignore_index
    with (paths.splits_dir / "test.csv").open(encoding="utf-8") as f:
        masks = {r["stem"]: paths.raw_root / r["mask"] for r in csv.DictReader(f)}
    stems = list(results.test_stems)  # type: ignore[arg-type]
    runs = [(m, s) for m in results.models for s in results.seeds]
    jobs = [(masks[st], paths.cache_root / "test" / "masks" / f"{st}.png",
             [run_paths(cfg, m, s).predictions / f"{st}.png" for m, s in runs], c, ignore) for st in stems]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(ex.native_workers) as pool:
        res = list(pool.map(_native_one, jobs, chunksize=4))
    gt_cm = np.sum([r[0] for r in res], axis=0)
    per_image = np.stack([r[1] for r in res], axis=1)           # R x N x C x C
    gt_iou = iou_from_confusions(gt_cm)
    names = {cl.id: cl.name for cl in cfg.classes.classes}
    ids = _ids(cfg)
    native_runs = {run: per_image[i] for i, run in enumerate(runs)}
    native = ExperimentResultsView(results, native_runs)
    out: dict[str, Any] = {
        "seconds": time.perf_counter() - t0,
        "gt_pixel_agreement": float(np.trace(gt_cm) / gt_cm.sum()),
        "gt_iou": {names[k]: float(gt_iou[k]) for k in range(c)},
        "gt_iou_others_min": float(min(gt_iou[k] for k in range(c) if names[k] not in ex.small_classes)),
        "miou_native": {ids[m]: float(np.mean([_pooled_miou(native_runs[(m, s)]) for s in results.seeds]))
                        for m in results.models},
        "pooled": _bootstrap_diffs(cfg, native),
        "tests": _paired_tests(cfg, _image_scores(native, native.models)),
    }
    out["max_abs_miou_change"] = float(max(abs(out["miou_native"][ids[m]] - np.mean(
        [_pooled_miou(results.run(m, s).test.per_image) for s in results.seeds])) for m in results.models))  # type: ignore[union-attr]
    return out


class ExperimentResultsView:
    """Tampilan minimal ExperimentResults dengan confusion per foto pengganti (mis. resolusi asli)."""

    def __init__(self, base: ExperimentResults, per_image: dict[tuple[str, int], np.ndarray]) -> None:
        self.models, self.seeds, self.test_stems = base.models, base.seeds, base.test_stems
        self._per_image = per_image

    def run(self, model: str, seed: int) -> Any:
        cms = self._per_image[(model, seed)]

        class _Test:
            per_image = cms

        class _Run:
            test = _Test

        return _Run


# --------------------------------------------------------------------------- 6. ASPP

def aspp_tap_coverage(cfg: ProjectConfig) -> dict[str, Any]:
    """Porsi 8 tap di luar pusat (konvolusi 3x3 berdilatasi, padding nol) yang jatuh di dalam peta fitur."""
    arch = cfg.model(cfg.base.stats.comparisons[0][1]).arch_params
    stride = int(arch["encoder_output_stride"])
    rates = [int(r) for r in arch["decoder_atrous_rates"]]
    pp, crop = cfg.base.preprocess, cfg.base.train.crop_size
    sizes = {"train": (crop // stride, crop // stride),
             "eval": (pp.cache_height // stride, pp.cache_width // stride)}

    def inside(n: int, r: int) -> float:
        return max(0, n - r) / n

    out: dict[str, Any] = {"output_stride": stride, "max_rate": max(rates),
                           "feature_train_h": sizes["train"][0], "feature_train_w": sizes["train"][1],
                           "feature_eval_h": sizes["eval"][0], "feature_eval_w": sizes["eval"][1]}
    for name, (h, w) in sizes.items():
        for r in rates:
            ph, pw = inside(h, r), inside(w, r)
            frac = (2 * ph + 2 * pw + 4 * ph * pw) / 8
            out[f"{name}_r{r}"] = frac
            if r == max(rates):
                out[f"{name}_rmax"] = frac
    return out


def aspp_zeroed_val(cfg: ProjectConfig, results: ExperimentResults, ex: ExploratoryConfig) -> dict[str, Any]:
    """mIoU val dengan checkpoint terbaik apa adanya vs tap luar-pusat cabang dilasi terbesar dinolkan.

    Inferensi saja pada data val; juga mencatat apakah bobot tap itu masih sama dengan inisialisasi acaknya.
    """
    import torch

    from floodnet_seg.evaluation.metrics import metrics_from_confusion
    from floodnet_seg.models.factory import build_model
    from floodnet_seg.training.predict import evaluate_loader, make_eval_loader
    from floodnet_seg.utils.runtime import seed_everything, select_device

    device = select_device()
    nc, ign, amp = cfg.classes.num_classes, cfg.base.dataset.ignore_index, cfg.base.train.amp
    out: dict[str, Any] = {}
    loader = make_eval_loader(cfg, "val", device)
    try:
        for model_name in ex.aspp_models:
            rates = [int(r) for r in cfg.model(model_name).arch_params["decoder_atrous_rates"]]
            branch = 1 + rates.index(max(rates))      # convs: [1x1, laju1, laju2, laju3, pooling]
            for seed in results.seeds:
                ck = torch.load(run_paths(cfg, model_name, seed).best, map_location="cpu", weights_only=False)
                seed_everything(seed)
                init = build_model(cfg.model(model_name), nc, pretrained=False)
                model = build_model(cfg.model(model_name), nc, pretrained=False)
                model.load_state_dict(ck["model"])
                w = _depthwise(model, branch)
                w0 = _depthwise(init, branch)
                off = torch.ones_like(w, dtype=torch.bool)
                off[:, :, 1, 1] = False
                corr = float(np.corrcoef(w[off].detach().numpy(), w0[off].detach().numpy())[0, 1])
                model.to(device)
                base = metrics_from_confusion(evaluate_loader(model, loader, device, nc, ign, amp).confusion).miou
                with torch.no_grad():
                    wd = _depthwise(model, branch)
                    centre = wd[:, :, 1, 1].clone()
                    wd.zero_()
                    wd[:, :, 1, 1] = centre
                zeroed = metrics_from_confusion(evaluate_loader(model, loader, device, nc, ign, amp).confusion).miou
                out[f"{cfg.model(model_name).id}.s{seed}"] = {
                    "val_miou": base, "val_miou_zeroed": zeroed, "gain": zeroed - base,
                    "stored_best_val_miou": float(ck.get("val_miou", float("nan"))), "corr_with_init": corr}
                del model, init
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        loader.close()
    for mid in {k.split(".")[0] for k in out}:
        gains = [v["gain"] for k, v in out.items() if k.startswith(mid + ".")]
        corrs = [v["corr_with_init"] for k, v in out.items() if k.startswith(mid + ".")]
        out[f"{mid}.gain_min"], out[f"{mid}.gain_max"] = min(gains), max(gains)
        out[f"{mid}.gain_mean"] = float(np.mean(gains))
        out[f"{mid}.corr_min"] = min(corrs)
    return out


def _depthwise(model: Any, branch: int) -> Any:
    """Bobot konvolusi depthwise 3x3 cabang ASPP ke-``branch`` (smp DeepLabV3Plus, ASPP separable)."""
    return model.decoder.aspp[0].convs[branch][0][0].weight


# --------------------------------------------------------------------------- 7. profil latensi

def latency_profile(cfg: ProjectConfig, ex: ExploratoryConfig) -> dict[str, Any]:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from floodnet_seg.models.factory import build_model
    from floodnet_seg.training.predict import autocast

    ef, pp = cfg.base.efficiency, cfg.base.preprocess
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = cfg.base.train.cudnn_benchmark
    x = torch.zeros(ef.batch_size, 3, pp.cache_height, pp.cache_width, device=device)
    models = {m: build_model(cfg.model(m), cfg.classes.num_classes, pretrained=False).to(device).eval()
              for m in cfg.base.experiment.models}

    def latency(fn: Any) -> float:
        with torch.no_grad(), autocast(device, cfg.base.train.amp):
            for _ in range(ef.warmup_iters):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(ef.timed_iters):
                t = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t) * 1000)
        return float(np.median(times))

    def gflops(fn: Any) -> float:
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            fn()
        return counter.get_total_flops() / 1e9

    reps: dict[str, dict[str, list[float]]] = {m: {"full": [], "encoder": []} for m in models}
    for _ in range(ex.profile_repeats):
        for m, model in models.items():
            reps[m]["full"].append(latency(lambda model=model: model(x)))
            reps[m]["encoder"].append(latency(lambda model=model: model.encoder(x)))
    out: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0)}
    for m, model in models.items():
        full, enc = float(np.median(reps[m]["full"])), float(np.median(reps[m]["encoder"]))
        g_full, g_enc = gflops(lambda model=model: model(x)), gflops(lambda model=model: model.encoder(x))
        out[cfg.model(m).id] = {"full_ms": full, "encoder_ms": enc, "decoder_ms": full - enc,
                                "decoder_share": (full - enc) / full,
                                "gflops_full": g_full, "gflops_encoder": g_enc, "gflops_decoder": g_full - g_enc}
    return out


# --------------------------------------------------------------------------- 8. fakta data & konvergensi

def data_facts(cfg: ProjectConfig) -> dict[str, Any]:
    sizes: Counter[tuple[str, str]] = Counter()
    test_sizes: Counter[str] = Counter()
    with (cfg.base.paths.data_report_dir / "integrity.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = f"{row['image_w']}x{row['image_h']}"
            sizes[(key, row["split"])] += 1
            if row["split"] == "test":
                test_sizes[key] += 1
    totals = Counter()
    for (key, _), n in sizes.items():
        totals[key] += n
    ordered = sorted(totals, key=lambda k: -totals[k])
    pp = cfg.base.preprocess

    def compression(size: str) -> float:
        w, h = (int(v) for v in size.split("x"))
        return 1 - (pp.cache_width / w) / (pp.cache_height / h)   # pengecilan lebar relatif terhadap tinggi

    other = ordered[1] if len(ordered) > 1 else ordered[0]
    return {"sizes": {k: totals[k] for k in ordered}, "test_sizes": dict(test_sizes),
            "main_size": ordered[0].replace("x", " × "), "other_size": other.replace("x", " × "),
            "n_main": totals[ordered[0]], "n_other": totals[other] if len(ordered) > 1 else 0,
            "n_other_test": test_sizes.get(other, 0), "n_total": sum(totals.values()),
            "width_compression_other": compression(other)}


def convergence(cfg: ProjectConfig, results: ExperimentResults) -> dict[str, Any]:
    """Kenaikan mIoU val terbaik selama ``patience`` epoch terakhir tiap run (apakah latihan sudah mendatar)."""
    window = cfg.base.train.early_stopping.patience
    out: dict[str, Any] = {"window": window}
    gains = []
    for m in results.models:
        for s in results.seeds:
            hist = results.run(m, s).history
            val = np.asarray(hist["val_miou"], dtype=float)
            gain = float(np.nanmax(val) - np.nanmax(val[:-window])) if len(val) > window else float("nan")
            out[f"{cfg.model(m).id}.s{s}"] = gain
            gains.append(gain)
    out["max_gain"] = float(np.nanmax(gains))
    return out
