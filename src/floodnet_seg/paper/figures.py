"""Gambar paper (F8): grafik laporan versi Inggris pada DPI template, ditambah G1 (alur & desain perbandingan).

Semua angka di G1 dibaca dari ``configs/`` dan jumlah split dari hasil `floodnet check`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from floodnet_seg.config import ProjectConfig  # noqa: E402
from floodnet_seg.reporting import figures as rf  # noqa: E402
from floodnet_seg.reporting.analysis import TestAnalysis, analyze_test  # noqa: E402
from floodnet_seg.reporting.results import ExperimentResults, collect_results  # noqa: E402

BOX_FILL, BOX_EDGE = "#f3f6fb", "#1A3A6B"   # warna kotak diagram (selaras tabel template)


def with_dpi(cfg: ProjectConfig, dpi: int) -> ProjectConfig:
    """Salinan konfigurasi dengan DPI gambar diganti (grafik laporan memakai ``report.figure_dpi``)."""
    report = dataclasses.replace(cfg.base.report, figure_dpi=dpi)
    return dataclasses.replace(cfg, base=dataclasses.replace(cfg.base, report=report))


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str,
         edge: str = BOX_EDGE, fill: str = BOX_FILL) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h - 0.025, title, ha="center", va="top", fontsize=6.8, weight="bold", color=edge,
            linespacing=1.15)
    n_title = title.count("\n") + 1
    ax.text(x + w / 2, y + h - 0.03 - 0.05 * n_title, body, ha="center", va="top", fontsize=5.9,
            color=rf.TEXT_PRIMARY, linespacing=1.3)


def _arrow(ax: plt.Axes, a: tuple[float, float], b: tuple[float, float], text: str = "", color: str = BOX_EDGE) -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=color,
                                 shrinkA=1, shrinkB=1))
    if text:
        ax.text((a[0] + b[0]) / 2, min(a[1], b[1]) - 0.02, text, ha="center", va="top", fontsize=5.8,
                color=color, style="italic", linespacing=1.15)


def pipeline_diagram(cfg: ProjectConfig, split_counts: dict[str, int], path: Path, dpi: int) -> Path:
    """G1: (a) alur data -> pelatihan -> evaluasi; (b) desain perbandingan M1/M3/M2."""
    b = cfg.base
    aug, tr, pp = b.augment, b.train, b.preprocess
    models = {cfg.model(m).id: cfg.model(m) for m in b.experiment.models}
    colors = {cfg.model(m).id: rf.MODEL_COLORS[i % len(rf.MODEL_COLORS)] for i, m in enumerate(b.experiment.models)}
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = {s: split_counts.get(s, 0) for s in b.dataset.splits}
    top_y, h, w, gap = 0.56, 0.37, 0.166, 0.036
    xs = [0.008 + i * (w + gap) for i in range(5)]
    boxes = [
        ("FloodNet v1.0", f"UAV RGB images\n{cfg.classes.num_classes} classes, official split\n"
         + "\n".join(f"{s}: {n[s]:,}" for s in b.dataset.splits)),
        ("Pre-processing", f"resize to\n{pp.cache_width}×{pp.cache_height} (cached)\nImageNet\nnormalisation"),
        ("Augmentation\n(training only)", f"scale {aug.scale_min:g}–{aug.scale_max:g}\nrandom crop {tr.crop_size}\n"
         f"flips, rot90\ncolour jitter, blur"),
        ("Training", f"CE + Dice loss\nAdamW, cosine\n≤ {tr.max_epochs} epochs\nseeds {', '.join(map(str, b.experiment.seeds))}\n"
         "best-val-mIoU epoch"),
        ("Evaluation\n(test set, once)", f"full {pp.cache_width}×{pp.cache_height}\nmIoU, per-class IoU\n"
         "Wilcoxon + Holm\nbootstrap CI\nparams, GFLOPs, latency"),
    ]
    for x, (title, body) in zip(xs, boxes):
        _box(ax, x, top_y, w, h, title, body)
    for i in range(4):
        _arrow(ax, (xs[i] + w, top_y + h / 2), (xs[i + 1], top_y + h / 2))
    ax.text(0.0, 0.965, "(a) Pipeline", fontsize=7.5, weight="bold", color=rf.TEXT_PRIMARY)
    ax.text(0.0, 0.47, "(b) Controlled comparison design", fontsize=7.5, weight="bold", color=rf.TEXT_PRIMARY)
    my, mh, mw = 0.13, 0.28, 0.25
    mx = {"M1": 0.008, "M3": 0.372, "M2": 0.736}
    for mid, x in mx.items():
        m = models[mid]
        if m.architecture == "Unet":
            dec = "U-Net decoder\n(skip connections, 4 scales)"
        else:
            rates = "/".join(map(str, m.arch_params.get("decoder_atrous_rates", [])))
            dec = f"DeepLabV3+ decoder\n(ASPP {rates}, OS {m.arch_params.get('encoder_output_stride', '')})"
        enc = m.encoder_name.replace("resnet", "ResNet-")
        _box(ax, x, my, mw, mh, f"{mid}\n{m.display_name}", f"{dec}\n{enc} encoder ({m.encoder_weights})",
             edge=colors[mid], fill="white")
    _arrow(ax, (mx["M1"] + mw, my + mh * 0.55), (mx["M3"], my + mh * 0.55), "decoder\neffect")
    _arrow(ax, (mx["M3"] + mw, my + mh * 0.55), (mx["M2"], my + mh * 0.55), "encoder\neffect")
    ax.annotate("", xy=(mx["M2"] + mw / 2, my - 0.005), xytext=(mx["M1"] + mw / 2, my - 0.005),
                arrowprops=dict(arrowstyle="-|>", color=rf.TEXT_SECONDARY, lw=0.9, connectionstyle="arc3,rad=0.12"))
    ax.text(0.5, 0.0, "main comparison M1 vs M2 = decoder effect + encoder effect", ha="center", va="bottom",
            fontsize=5.8, color=rf.TEXT_SECONDARY, style="italic")
    ax.set_ylim(-0.03, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def build_paper_figures(cfg: ProjectConfig, out_dir: Path, dpi: int, results: ExperimentResults | None = None,
                        ta: TestAnalysis | None = None) -> dict[str, Path]:
    """Semua gambar paper (bahasa Inggris). Kunci = sumber yang dipakai ``@fig`` di naskah."""
    pcfg = with_dpi(cfg, dpi)
    results = results or collect_results(pcfg)
    ta = ta or analyze_test(pcfg, results)
    figs = {
        "G1": pipeline_diagram(pcfg, results.split_counts, out_dir / "G1_pipeline.png", dpi),
        "G2": rf.class_distribution(pcfg, results.class_stats, out_dir / "G2_class_distribution.png", "en"),
        "G3": rf.class_iou(pcfg, ta, out_dir / "G3_class_iou.png", "en"),
        "G4": rf.confusion_matrices(pcfg, ta, out_dir / "G4_confusion.png", "en"),
        "G5": rf.training_curves(pcfg, results, out_dir / "G5_training_curves.png", "en"),
        "G6": rf.examples(pcfg, ta, out_dir / "G6_examples.png", "en"),
        "G7": rf.accuracy_latency(pcfg, ta, results.efficiency, out_dir / "G7_accuracy_latency.png", "en"),
    }
    for model, s in ta.models.items():
        figs[f"G8_{s.model_id}"] = rf.failures(pcfg, ta, model, out_dir / f"G8_failures_{s.model_id}.png", "en")
    return figs


def existing_figures(out_dir: Path) -> dict[str, Path]:
    """Gambar yang sudah ada di ``out_dir`` dengan kunci yang sama seperti :func:`build_paper_figures`."""
    out = {}
    for p in sorted(out_dir.glob("G*.png")):
        parts = p.stem.split("_")
        out[f"G8_{parts[-1]}" if parts[0] == "G8" else parts[0]] = p
    return out
