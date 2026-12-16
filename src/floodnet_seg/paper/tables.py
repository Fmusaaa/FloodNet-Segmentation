"""Tabel paper (F8) dibangun dari angka laporan (``facts``); judul kolom dalam bahasa naskah.

Label tabel (dipakai ``@table LABEL`` di naskah): ``setup``, ``main``, ``perclass``, ``stats``, ``efficiency``,
``literature``.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from floodnet_seg.config import ProjectConfig
from floodnet_seg.paper.docx_writer import TableSpec
from floodnet_seg.paper.facts import Facts, fmt, read_csv

MODELS = ("M1", "M2", "M3")
# Istilah Indonesia di kolom `model` literatur_floodnet.yaml -> Inggris untuk naskah Inggris.
LIT_TERMS_EN = {"(usulan)": "(proposed)", "decoder ringan": "lightweight decoder"}
COMPARISONS = ("M2-M1", "M3-M1", "M2-M3")

H: dict[str, dict[str, str]] = {
    "en": {
        "item": "Item", "value": "Value", "model": "Model", "miou": "mIoU (%)", "ci": "95% CI (%)",
        "mdice": "mDice (%)", "pacc": "Pixel acc. (%)", "macc": "Mean class acc. (%)", "class": "Class",
        "share": "Test pixels (%)", "iou": "IoU {m} (%)", "diff": "Δ M2−M1 (pp)", "diff3": "Δ M3−M1 (pp)", "comparison": "Comparison",
        "factor": "Factor", "dmiou": "Δ mIoU (pp)", "wlt": "Wins / losses / ties", "pholm": "p (Holm)",
        "r": "r (rank-biserial)", "params": "Params (M)", "gflops": "GFLOPs", "gpu": "GPU latency (ms)",
        "cpu": "CPU latency (ms)", "train": "Training time (h)", "study": "Study", "classes": "Classes",
        "eval": "Evaluated on", "input": "Input (px)", "main": "total (main)", "decoder": "decoder",
        "encoder": "encoder depth", "this": "This study", "val": "val", "test": "test", "unknown": "n/r",
        "single": "single run", "seeds": "mean of {n} seeds", "head": "DeepLabV3+ head",
    },
    "id": {
        "item": "Butir", "value": "Nilai", "model": "Model", "miou": "mIoU (%)", "ci": "CI 95% (%)",
        "mdice": "mDice (%)", "pacc": "Akurasi piksel (%)", "macc": "Rerata akurasi kelas (%)", "class": "Kelas",
        "share": "Piksel uji (%)", "iou": "IoU {m} (%)", "diff": "Δ M2−M1 (poin)", "diff3": "Δ M3−M1 (poin)", "comparison": "Perbandingan",
        "factor": "Faktor", "dmiou": "Δ mIoU (poin)", "wlt": "Menang / kalah / seri", "pholm": "p (Holm)",
        "r": "r (rank-biserial)", "params": "Parameter (juta)", "gflops": "GFLOPs", "gpu": "Latensi GPU (ms)",
        "cpu": "Latensi CPU (ms)", "train": "Waktu latih (jam)", "study": "Studi", "classes": "Kelas",
        "eval": "Dievaluasi di", "input": "Input (px)", "main": "total (utama)", "decoder": "decoder",
        "encoder": "kedalaman encoder", "this": "Penelitian ini", "val": "val", "test": "uji", "unknown": "t/d",
        "single": "satu kali pelatihan", "seeds": "rerata {n} seed", "head": "head DeepLabV3+",
    },
}


def _clean_cpu(name: str) -> str:
    """Nama CPU tanpa merek dagang dan awalan generasi (mis. "13th Gen Intel(R) Core(TM) i7" -> "Intel Core i7")."""
    name = re.sub(r"\((R|TM)\)", "", name)
    name = re.sub(r"^\d+(st|nd|rd|th) Gen\s+", "", name)
    return re.sub(r"\s+", " ", name).strip()


def build_tables(cfg: ProjectConfig, facts: Facts, lang: str, cite: Callable[[str], str]) -> dict[str, TableSpec]:
    """``cite(kunci)`` -> nomor sitasi "[n]" sesuai urutan naskah."""
    h = H[lang]
    f = lambda key, spec: fmt(facts.raw(key), spec, lang)  # noqa: E731
    pm = lambda m, col, spec="pct2": f"{f(f'T1.{m}.{col}_mean', spec)} ± {f(f'T1.{m}.{col}_sd', spec)}"  # noqa: E731
    best = max(range(len(MODELS)), key=lambda i: facts.raw(f"T1.{MODELS[i]}.miou_mean"))
    tables: dict[str, TableSpec] = {}

    b = cfg.base
    tr, aug = b.train, b.augment
    rows_setup = [
        ["Hardware" if lang == "en" else "Perangkat keras", f"{facts.raw('S.gpu')} ({f('S.gpu_vram_gb', 'f0')} GB), {_clean_cpu(str(facts.raw('S.cpu')))}"],
        ["Software" if lang == "en" else "Perangkat lunak",
         f"Python {facts.raw('S.python')}, PyTorch {facts.raw('S.torch')}, CUDA {facts.raw('S.cuda')}, "
         f"segmentation-models-pytorch {facts.raw('S.segmentation_models_pytorch')}"],
        ["Input", f"{b.preprocess.cache_width}×{b.preprocess.cache_height}; " +
         (f"random crop {tr.crop_size}×{tr.crop_size}" if lang == "en" else f"crop acak {tr.crop_size}×{tr.crop_size}")],
        ["Augmentation", f"scale {aug.scale_min:g}–{aug.scale_max:g}; flip H/V p = {aug.hflip_p:g}; rot90 p = {aug.rot90_p:g}; "
         f"brightness/contrast/saturation ±{aug.brightness:g}; hue ±{aug.hue_degrees}°; blur p = {aug.gaussian_blur_p:g}"]
        if lang == "en" else
        ["Augmentasi", f"skala {aug.scale_min:g}–{aug.scale_max:g}; flip H/V p = {aug.hflip_p:g}; rot90 p = {aug.rot90_p:g}; "
         f"kecerahan/kontras/saturasi ±{aug.brightness:g}; hue ±{aug.hue_degrees}°; blur p = {aug.gaussian_blur_p:g}"],
        ["Loss", f"CE + Dice ({tr.loss.ce_weight:g} : {tr.loss.dice_weight:g}), " +
         ("no class weights" if lang == "en" else "tanpa bobot kelas")],
        ["Optimiser" if lang == "en" else "Optimizer",
         f"AdamW, lr = {tr.optimizer.lr:g}, weight decay = {tr.optimizer.weight_decay:g}"],
        ["Schedule" if lang == "en" else "Jadwal",
         f"{tr.scheduler.warmup_epochs} " + ("warm-up epochs + cosine; max" if lang == "en" else "epoch warmup + cosine; maks.")
         + f" {tr.max_epochs} " + ("epochs" if lang == "en" else "epoch") + f"; early stopping (val mIoU, patience {tr.early_stopping.patience})"],
        ["Batch / AMP", f"{tr.batch_size} / {'yes' if tr.amp else 'no'}" if lang == "en"
         else f"{tr.batch_size} / {'ya' if tr.amp else 'tidak'}"],
        ["Seeds" if lang == "en" else "Seed", ", ".join(map(str, b.experiment.seeds))],
        ["Statistics", f"Wilcoxon signed-rank + Holm (α = {b.stats.alpha:g}); paired percentile bootstrap, "
         f"{fmt(b.stats.bootstrap_resamples, 'int', lang)} resamples"] if lang == "en" else
        ["Statistik", f"Wilcoxon peringkat bertanda + Holm (α = {b.stats.alpha:g}); bootstrap persentil berpasangan, "
         f"{fmt(b.stats.bootstrap_resamples, 'int', lang)} resampel"],
    ]
    if lang == "id":  # desimal koma, kecuali nomor versi perangkat lunak / nama perangkat
        rows_setup = [r if i < 2 else [r[0], re.sub(r"(\d)\.(\d)", r"\1,\2", r[1])] for i, r in enumerate(rows_setup)]
        # pemisah ribuan ikut terubah oleh regex di atas: kembalikan jumlah resampel ke format Indonesia (2.000)
        n_res = fmt(b.stats.bootstrap_resamples, "int", lang)
        rows_setup = [[r[0], r[1].replace(f"{n_res.replace('.', ',')} resampel", f"{n_res} resampel")] for r in rows_setup]
    tables["setup"] = TableSpec([h["item"], h["value"]], rows_setup, [1.1, 4.0], left_cols=(0, 1))

    rows = []
    for m in MODELS:
        rows.append([f"{m} {facts.raw(f'M.{m}.display')}", pm(m, "miou"),
                     f"{f(f'T1.{m}.miou_ci_low', 'pct2')}–{f(f'T1.{m}.miou_ci_high', 'pct2')}",
                     pm(m, "mdice"), pm(m, "pixel_acc"), pm(m, "mean_class_acc")])
    tables["main"] = TableSpec([h["model"], h["miou"], h["ci"], h["mdice"], h["pacc"], h["macc"]], rows,
                               [2.4, 1.4, 1.3, 1.4, 1.4, 1.5], best_rows=(best,))

    rows = []
    for name in cfg.classes.names:
        ious = [facts.raw(f"T2.{name}.{m}_iou_mean") for m in MODELS]
        top = max(ious)
        cells = [f"**{fmt(v, 'pct1', lang)}**" if v == top else fmt(v, "pct1", lang) for v in ious]
        rows.append([name, f(f"T6.{name}.pixel_fraction_test", "pct2"), *cells,
                     *[f"{f(f'T2.{name}.{c}_diff', 'spct1')} "
                       f"[{f(f'T2.{name}.{c}_ci_low', 'spct1')}, {f(f'T2.{name}.{c}_ci_high', 'spct1')}]"
                       for c in ("M2_minus_M1", "M3_minus_M1")]])
    tables["perclass"] = TableSpec([h["class"], h["share"], *[h["iou"].format(m=m) for m in MODELS], h["diff"],
                                    h["diff3"]], rows, [1.7, 0.9, 0.85, 0.85, 0.85, 1.7, 1.7])

    rows = []
    for c in COMPARISONS:
        kind = str(facts.raw(f"T3.{c}.kind"))
        rows.append([c.replace("-", " − "), h["head" if kind == "decoder" else kind], f(f"T3.{c}.miou_diff", "spct2"),
                     f"{f(f'T3.{c}.ci_low', 'spct2')} to {f(f'T3.{c}.ci_high', 'spct2')}" if lang == "en"
                     else f"{f(f'T3.{c}.ci_low', 'spct2')} s.d. {f(f'T3.{c}.ci_high', 'spct2')}",
                     f"{f(f'T3.{c}.wins_b', 'int')} / {f(f'T3.{c}.wins_a', 'int')} / {f(f'T3.{c}.ties', 'int')}",
                     f(f"T3.{c}.p_holm", "p").replace("= ", ""), f(f"T3.{c}.rank_biserial", "f2")])
    tables["stats"] = TableSpec([h["comparison"], h["factor"], h["dmiou"], h["ci"].replace("(%)", "(pp)" if lang == "en" else "(poin)"),
                                 h["wlt"], h["pholm"], h["r"]], rows, [1.1, 1.2, 1.1, 1.6, 1.6, 0.9, 1.0])

    rows = []
    for m in MODELS:
        rows.append([f"{m} {facts.raw(f'M.{m}.display')}", f(f"T4.{m}.parameters_million", "f2"),
                     f(f"T4.{m}.gflops", "f1"), f(f"T4.{m}.accel_ms_median", "f1"), f(f"T4.{m}.cpu_ms_median", "f0"),
                     f"{f(f'T4.{m}.train_hours_mean', 'f2')} ± {f(f'T4.{m}.train_hours_sd', 'f2')}"])
    fastest = min(range(len(MODELS)), key=lambda i: facts.raw(f"T4.{MODELS[i]}.accel_ms_median"))
    tables["efficiency"] = TableSpec([h["model"], h["params"], h["gflops"], h["gpu"], h["cpu"], h["train"]], rows,
                                     [2.4, 1.1, 1.0, 1.3, 1.3, 1.4], best_rows=(fastest,))

    lit = read_csv(cfg.base.paths.results_root / "report" / "tables" / "T7_literatur.csv")
    rows = []
    for r in lit:
        if r["ref"] == "ini":
            continue
        miou = r["miou_percent"]
        if miou in ("", None):
            continue
        ev = {"test": h["test"], "val": h["val"]}.get(str(r["eval_split"]), h["unknown"])
        inp = str(r["input"]).replace("resize ", "").replace("crop ", "")
        inp = inp if any(ch.isdigit() for ch in inp) else h["unknown"]
        classes = r["classes"] if isinstance(r["classes"], int) else h["unknown"]
        model = str(r["model"])
        if lang == "en":
            for term, en in LIT_TERMS_EN.items():
                model = model.replace(term, en)
        runs = h["unknown"] if str(r.get("source", "")).startswith("abstrak") else h["single"]
        rows.append([f"{model} {cite(str(r['ref']))}", str(classes), f"{ev}, {runs}", inp,
                     fmt(float(miou) / 100, "pct1", lang)])
    n_seeds = len(b.experiment.seeds)
    for m in MODELS:
        for n_cls in (cfg.classes.num_classes, cfg.classes.num_classes - 1):
            key = f"X.{m}.miou{n_cls}"
            label = f"{m} {facts.raw(f'M.{m}.display')} ({h['this']})"
            rows.append([label, str(n_cls), f"{h['test']}, {h['seeds'].format(n=n_seeds)}",
                         f"{b.preprocess.cache_width}×{b.preprocess.cache_height}", fmt(facts.raw(key), "pct1", lang)])
    tables["literature"] = TableSpec([h["study"], h["classes"], h["eval"], h["input"], h["miou"]], rows,
                                     [3.0, 0.8, 1.9, 1.1, 0.9])
    return tables
