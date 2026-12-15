"""Grafik laporan (PRD §13.2). PNG statis lewat matplotlib (tanpa PyTorch).

Teks grafik bisa Indonesia (laporan, ``lang="id"``) atau Inggris (paper F8, ``lang="en"``).
Warna model memakai palet kategorikal tetap (urutan sesuai ``experiment.models``, tidak pernah diputar);
warna kelas pada peta segmentasi = palet resmi FloodNet dari ``classes.yaml``. Peta panas confusion
matrix memakai satu rona (biru, terang -> gelap). Setiap grafik punya tabel angka padanannya di RINGKASAN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # tanpa jendela; aman di proses latar / server

import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from floodnet_seg.config import ProjectConfig  # noqa: E402
from floodnet_seg.data.cache import cache_paths  # noqa: E402
from floodnet_seg.reporting.analysis import TestAnalysis  # noqa: E402
from floodnet_seg.reporting.results import ExperimentResults  # noqa: E402
from floodnet_seg.training.runs import run_paths  # noqa: E402

# --- Gaya (tata letak, bukan angka eksperimen) -------------------------------------------------
MODEL_COLORS = ("#257de0", "#f47230", "#00b894")   # palet kategorikal tervalidasi (slot 1-3)
SPLIT_COLORS = MODEL_COLORS                         # grafik terpisah: train / val / test
SEQ_LIGHT, SEQ_DARK = "#ffffff", "#0e3d7e"          # ramp biru untuk confusion matrix
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"
IGNORE_COLOR = (128, 128, 128)                      # piksel ignore_index pada peta segmentasi
SEED_STYLES = ("-", "--", ":")
PANEL_WIDTH_PX = 512                                # foto diperkecil untuk gambar contoh
MASK_EXT = ".png"

TEXT: dict[str, dict[str, str]] = {
    "id": {
        "pixel_share": "Porsi piksel (%; skala log)", "class_dist": "Distribusi piksel per kelas",
        "iou": "IoU test (rerata {n} seed ± sd)", "class_iou": "IoU per kelas",
        "true": "Label sebenarnya", "pred": "Tebakan model", "confusion": "Confusion matrix (% per baris)",
        "epoch": "Epoch", "val_miou": "mIoU val", "loss": "Loss", "train_loss": "loss latih",
        "val_loss": "loss val", "best": "terbaik", "curves": "Kurva pelatihan",
        "photo": "Foto", "gt": "Label (GT)", "examples": "Contoh prediksi (seed {seed})",
        "latency_gpu": "Latensi {dev} median (ms, batch 1)", "latency_cpu": "Latensi CPU median (ms, batch 1)",
        "miou_test": "mIoU test (rerata ± sd)", "acc_latency": "Akurasi vs latensi",
        "failures": "Kasus gagal {model} (seed {seed})", "img_miou": "mIoU foto", "seed_mean": "rerata seed",
    },
    "en": {
        "pixel_share": "Pixel share (%; log scale)", "class_dist": "Pixel distribution per class",
        "iou": "Test IoU (mean of {n} seeds ± sd)", "class_iou": "Per-class IoU",
        "true": "True label", "pred": "Predicted", "confusion": "Confusion matrix (% per row)",
        "epoch": "Epoch", "val_miou": "Val mIoU", "loss": "Loss", "train_loss": "train loss",
        "val_loss": "val loss", "best": "best", "curves": "Training curves",
        "photo": "Image", "gt": "Ground truth", "examples": "Example predictions (seed {seed})",
        "latency_gpu": "Median {dev} latency (ms, batch 1)", "latency_cpu": "Median CPU latency (ms, batch 1)",
        "miou_test": "Test mIoU (mean ± sd)", "acc_latency": "Accuracy vs latency",
        "failures": "Failure cases {model} (seed {seed})", "img_miou": "image mIoU", "seed_mean": "seed mean",
    },
}


def _style() -> None:
    plt.rcParams.update({
        "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY, "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "font.size": 9, "lines.linewidth": 2,
    })


def _save(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def model_color(cfg: ProjectConfig, model: str) -> str:
    return MODEL_COLORS[cfg.base.experiment.models.index(model) % len(MODEL_COLORS)]


def _class_names(cfg: ProjectConfig) -> list[str]:
    return list(cfg.classes.names)


def _class_lut(cfg: ProjectConfig) -> np.ndarray:
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:] = IGNORE_COLOR
    for c in cfg.classes.classes:
        lut[int(c.id)] = c.color  # type: ignore[index, arg-type]
    return lut


def _legend_patches(cfg: ProjectConfig) -> list[Patch]:
    return [Patch(facecolor=np.array(c.color) / 255, edgecolor=TEXT_SECONDARY, label=f"{c.id} {c.name}")  # type: ignore[arg-type]
            for c in cfg.classes.ordered()]


# --- G2 ------------------------------------------------------------------------------------------
def class_distribution(cfg: ProjectConfig, class_stats: list[dict[str, Any]], path: Path, lang: str = "id") -> Path:
    """G2: porsi piksel tiap kelas per split (skala log agar kelas 0,2% tetap terlihat)."""
    _style()
    t = TEXT[lang]
    names = _class_names(cfg)
    splits = list(cfg.base.dataset.splits)
    share = {(r["split"], int(r["class_id"])): 100 * float(r["pixel_fraction"]) for r in class_stats}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(names))
    height = 0.8 / len(splits)
    for i, split in enumerate(splits):
        vals = [share.get((split, k), np.nan) for k in range(len(names))]
        ax.barh(y + (i - (len(splits) - 1) / 2) * height, vals, height=height * 0.9,
                color=SPLIT_COLORS[i % len(SPLIT_COLORS)], label=split)
    train = [share.get((splits[0], k), np.nan) for k in range(len(names))]
    for k, v in enumerate(train):  # label nilai hanya untuk split pertama (selektif)
        ax.text(v * 1.15, k - (len(splits) - 1) / 2 * height, f"{v:.2f}%", va="center", fontsize=7,
                color=TEXT_SECONDARY)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel(t["pixel_share"])
    ax.set_title(t["class_dist"], loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save(fig, path, cfg.base.report.figure_dpi)


# --- G3 ------------------------------------------------------------------------------------------
def class_iou(cfg: ProjectConfig, ta: TestAnalysis, path: Path, lang: str = "id") -> Path:
    """G3: IoU per kelas tiap model (rerata seed ± sd), kelas diurutkan dari tersulit."""
    _style()
    t = TEXT[lang]
    names = _class_names(cfg)
    models = list(ta.models)
    mean_all = np.nanmean([ta.models[m].class_iou_mean for m in models], axis=0)
    order = np.argsort(np.nan_to_num(mean_all, nan=np.inf), kind="stable")
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(order))
    height = 0.8 / len(models)
    for i, m in enumerate(models):
        s = ta.models[m]
        ax.barh(y + (i - (len(models) - 1) / 2) * height, s.class_iou_mean[order], height=height * 0.9,
                xerr=np.nan_to_num(s.class_iou_sd[order]), color=model_color(cfg, m),
                error_kw={"elinewidth": 1, "ecolor": TEXT_SECONDARY}, label=f"{s.model_id} {s.display_name}")
    ax.set_yticks(y, [names[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(t["iou"].format(n=next(iter(ta.models.values())).class_iou.shape[0]))
    ax.set_title(t["class_iou"], loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save(fig, path, cfg.base.report.figure_dpi)


# --- G4 ------------------------------------------------------------------------------------------
def confusion_matrices(cfg: ProjectConfig, ta: TestAnalysis, path: Path, lang: str = "id") -> Path:
    """G4: confusion matrix ternormalisasi per baris (jumlah semua seed), satu panel per model."""
    _style()
    t = TEXT[lang]
    names = _class_names(cfg)
    cmap = LinearSegmentedColormap.from_list("seq_blue", [SEQ_LIGHT, SEQ_DARK])
    models = list(ta.models)
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models) + 1.2, 5.2), squeeze=False)
    for j, (ax, m) in enumerate(zip(axes[0], models)):
        cm = ta.models[m].confusion.astype(np.float64)
        rows = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0) * 100
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        ax.grid(False)
        for g in range(len(names)):
            for p in range(len(names)):
                v = pct[g, p]
                if v >= 0.5:  # sel < 0,5% dikosongkan agar terbaca
                    ax.text(p, g, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if v > 50 else TEXT_PRIMARY)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), names if j == 0 else [], fontsize=7)
        ax.set_xlabel(t["pred"])
        if j == 0:
            ax.set_ylabel(t["true"])
        s = ta.models[m]
        ax.set_title(f"{s.model_id} {s.display_name}", loc="left")
    fig.suptitle(t["confusion"], x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, path, cfg.base.report.figure_dpi)


# --- G5 ------------------------------------------------------------------------------------------
def training_curves(cfg: ProjectConfig, results: ExperimentResults, path: Path, lang: str = "id") -> Path:
    """G5: mIoU val dan loss per epoch; satu kolom per model, garis per seed, titik = epoch terbaik."""
    _style()
    t = TEXT[lang]
    models = results.models
    fig, axes = plt.subplots(2, len(models), figsize=(4.2 * len(models), 6), sharex=True, squeeze=False)
    for j, m in enumerate(models):
        color = model_color(cfg, m)
        top, bottom = axes[0][j], axes[1][j]
        for i, seed in enumerate(results.seeds):
            run = results.runs.get((m, seed))
            if run is None or not run.history:
                continue
            h, style = run.history, SEED_STYLES[i % len(SEED_STYLES)]
            top.plot(h["epoch"], h["val_miou"], style, color=color, lw=1.5, label=f"seed {seed}")
            b = int(np.nanargmax(h["val_miou"]))
            top.plot(h["epoch"][b], h["val_miou"][b], "o", ms=6, color=color, mec="white", mew=1.5)
            bottom.plot(h["epoch"], h["train_loss"], style, color=color, lw=1.5, alpha=0.45)
            bottom.plot(h["epoch"], h["val_loss"], style, color=color, lw=1.5)
        mcfg = cfg.model(m)
        top.set_title(f"{mcfg.id} {mcfg.display_name}", loc="left")
        top.set_ylabel(t["val_miou"])
        bottom.set_ylabel(t["loss"])
        bottom.set_xlabel(t["epoch"])
        top.legend(loc="lower right", fontsize=7, title=f"o = {t['best']}", title_fontsize=7)
        bottom.text(0.98, 0.95, f"{t['val_loss']}: pekat / {t['train_loss']}: pudar" if lang == "id"
                    else f"{t['val_loss']}: solid / {t['train_loss']}: faded",
                    transform=bottom.transAxes, ha="right", va="top", fontsize=7, color=TEXT_SECONDARY)
    fig.suptitle(t["curves"], x=0.01, ha="left")
    return _save(fig, path, cfg.base.report.figure_dpi)


# --- Peta segmentasi (G6, G8) --------------------------------------------------------------------
def _panel(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= PANEL_WIDTH_PX:
        return image
    new_h = round(h * PANEL_WIDTH_PX / w)
    return cv2.resize(image, (PANEL_WIDTH_PX, new_h), interpolation=cv2.INTER_NEAREST)


def _read_triplet(cfg: ProjectConfig, stem: str) -> tuple[np.ndarray, np.ndarray]:
    image_path, mask_path = cache_paths(cfg.base.paths.cache_root, "test", stem, cfg.base.preprocess.cache_image_ext)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if image is None or mask is None:
        raise FileNotFoundError(f"Cache test hilang: {image_path} / {mask_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask


def _read_prediction(cfg: ProjectConfig, model: str, seed: int, stem: str) -> np.ndarray:
    path = run_paths(cfg, model, seed).predictions / f"{stem}{MASK_EXT}"
    pred = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pred is None:
        raise FileNotFoundError(f"Prediksi hilang: {path}")
    return pred


Panel = tuple[str, np.ndarray, str]  # (judul kolom, gambar RGB atau peta kelas, keterangan di bawah panel)


def _segmentation_grid(cfg: ProjectConfig, rows: list[tuple[str, list[Panel]]],
                       title: str, path: Path) -> Path:
    _style()
    lut = _class_lut(cfg)
    n_cols = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(2.6 * n_cols, 2.45 * len(rows) + 0.9), squeeze=False)
    for r, (row_label, panels) in enumerate(rows):
        for c, (col_label, array, caption) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(_panel(array if array.ndim == 3 else lut[array]))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(col_label, fontsize=9)
            if caption:
                ax.set_xlabel(caption, fontsize=8, color=TEXT_SECONDARY)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=8)
    fig.legend(handles=_legend_patches(cfg), loc="lower center", ncol=5, fontsize=7)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97), h_pad=1.5)
    return _save(fig, path, cfg.base.report.figure_dpi)


def examples(cfg: ProjectConfig, ta: TestAnalysis, path: Path, lang: str = "id") -> Path:
    """G6: foto, label, dan prediksi tiap model untuk foto contoh (dipilih merata menurut peringkat)."""
    t = TEXT[lang]
    seed = cfg.base.report.example_seed
    rows = []
    for stem in ta.example_stems:
        image, mask = _read_triplet(cfg, stem)
        i = ta.stems.index(stem)
        panels: list[Panel] = [(t["photo"], image, ""), (t["gt"], mask, "")]
        for m, s in ta.models.items():
            score = s.image_miou_seed[s.seeds.index(seed), i]
            panels.append((s.model_id, _read_prediction(cfg, m, seed, stem), f"{t['img_miou']} {score:.2f}"))
        rows.append((stem, panels))
    return _segmentation_grid(cfg, rows, t["examples"].format(seed=seed), path)


def failures(cfg: ProjectConfig, ta: TestAnalysis, model: str, path: Path, lang: str = "id") -> Path:
    """G8: foto dengan mIoU terendah untuk satu model: foto, label, prediksi."""
    t = TEXT[lang]
    seed = cfg.base.report.example_seed
    s = ta.models[model]
    rows = []
    for case in ta.failure_cases[model]:
        image, mask = _read_triplet(cfg, case.stem)
        score = s.image_miou_seed[s.seeds.index(seed), ta.stems.index(case.stem)]
        panels: list[Panel] = [(t["photo"], image, ""), (t["gt"], mask, ""),
                               (s.model_id, _read_prediction(cfg, model, seed, case.stem),
                                f"{t['img_miou']} {score:.2f} ({t['seed_mean']} {case.miou:.2f})")]
        rows.append((case.stem, panels))
    return _segmentation_grid(cfg, rows, t["failures"].format(model=f"{s.model_id} {s.display_name}", seed=seed),
                              path)


# --- G7 ------------------------------------------------------------------------------------------
def accuracy_latency(cfg: ProjectConfig, ta: TestAnalysis, efficiency: list[dict[str, Any]], path: Path,
                     lang: str = "id") -> Path:
    """G7: mIoU test terhadap latensi (akselerator & CPU), satu titik per model."""
    _style()
    t = TEXT[lang]
    eff = {r["model"]: r for r in efficiency}
    accel = next((r["accel_device"] for r in efficiency if r.get("accel_device")), "")
    panels = ([("accel_ms_median", t["latency_gpu"].format(dev=accel.upper()))] if accel else []) + \
             [("cpu_ms_median", t["latency_cpu"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), squeeze=False)
    for ax, (key, label) in zip(axes[0], panels):
        for m, s in ta.models.items():
            if m not in eff:
                continue
            x = float(eff[m][key])
            y, sd = s.metrics["miou"].mean, s.metrics["miou"].sd
            ax.errorbar(x, y, yerr=0 if np.isnan(sd) else sd, fmt="o", ms=9, color=model_color(cfg, m),
                        mec="white", mew=2, ecolor=TEXT_SECONDARY, elinewidth=1, capsize=3)
            ax.annotate(f"{s.model_id}", (x, y), xytext=(8, 4), textcoords="offset points", fontsize=8)
        ax.set_xlabel(label)
        ax.set_ylabel(t["miou_test"])
    fig.suptitle(t["acc_latency"], x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path, cfg.base.report.figure_dpi)
