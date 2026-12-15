"""Tabel laporan (PRD §13.1): tiap tabel ditulis sebagai CSV (angka lengkap) dan Markdown (dibulatkan)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from floodnet_seg.config import ProjectConfig
from floodnet_seg.reporting.analysis import KIND_DECODER, KIND_ENCODER, KIND_MAIN, TestAnalysis

KIND_LABEL = {KIND_MAIN: "pertanyaan utama", KIND_DECODER: "efek decoder (encoder sama)",
              KIND_ENCODER: "efek encoder (decoder sama)", "other": "lainnya"}
_P_FLOOR = 0.001  # p di bawah ini ditulis "< 0,001"


def fnum(x: Any, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{float(x):.{digits}f}"


def fpm(mean: float, sd: float, digits: int = 4) -> str:
    return fnum(mean, digits) if math.isnan(sd) else f"{fnum(mean, digits)} ± {fnum(sd, digits)}"


def fci(lo: float, hi: float, digits: int = 4) -> str:
    return f"[{fnum(lo, digits)}, {fnum(hi, digits)}]"


def fsigned(x: float, digits: int = 4) -> str:
    return "–" if math.isnan(x) else f"{x:+.{digits}f}"


def fp(p: float) -> str:
    if math.isnan(p):
        return "–"
    return f"< {_P_FLOOR}" if p < _P_FLOOR else f"{p:.3f}"


@dataclass
class Table:
    name: str                     # nama berkas, mis. "T1_utama"
    title: str
    columns: list[str]
    rows: list[list[Any]] = field(default_factory=list)       # nilai mentah -> CSV
    display: list[list[str]] = field(default_factory=list)    # teks -> Markdown
    note: str = ""
    csv_columns: list[str] | None = None                      # nama kolom mesin untuk CSV (bila beda)

    def add(self, raw: list[Any], shown: list[str]) -> None:
        self.rows.append(raw)
        self.display.append(shown)

    def markdown(self) -> str:
        head = "| " + " | ".join(self.columns) + " |\n|" + "---|" * len(self.columns) + "\n"
        body = "".join("| " + " | ".join(r) + " |\n" for r in self.display)
        note = f"\n{self.note}\n" if self.note else ""
        return head + body + note


def training_table(rows: list[dict[str, Any]]) -> Table:
    t = Table("T0_status_run", "Status & pelatihan per run",
              ["Model", "Seed", "Status", "Epoch", "Epoch terbaik", "mIoU val terbaik", "Alasan berhenti",
               "Waktu latih (jam)", "Detik/epoch"])
    for r in rows:
        t.add([r.get("model_id"), r["seed"], r["status"], r.get("epochs_done"), r.get("best_epoch"),
               r.get("best_val_miou"), r.get("stop_reason"), r.get("train_hours"), r.get("seconds_per_epoch")],
              [f"{r.get('model_id')} {r['model']}", str(r["seed"]), r["status"], str(r.get("epochs_done", "–")),
               str(r.get("best_epoch", "–")), fnum(r.get("best_val_miou")), r.get("stop_reason") or "–",
               fnum(r.get("train_hours"), 2), fnum(r.get("seconds_per_epoch"), 1)])
    t.note = "mIoU val hanya dipakai memilih checkpoint (epoch terbaik); bukan hasil akhir."
    return t


def main_table(ta: TestAnalysis) -> Table:
    t = Table("T1_utama", "Hasil utama pada test (rerata ± sd antar-seed)",
              ["Model", "mIoU", f"CI {100 * (1 - ta.alpha):.0f}% mIoU", "Mean Dice", "Pixel acc.",
               "Mean class acc.", "mIoU tergenang"])
    for s in ta.models.values():
        m = s.metrics
        t.add([s.model_id, m["miou"].mean, m["miou"].sd, s.miou_ci[0], s.miou_ci[1], m["mdice"].mean, m["mdice"].sd,
               m["pixel_acc"].mean, m["pixel_acc"].sd, m["mean_class_acc"].mean, m["mean_class_acc"].sd,
               m["flooded_miou"].mean, m["flooded_miou"].sd],
              [f"{s.model_id} {s.display_name}", fpm(m["miou"].mean, m["miou"].sd), fci(*s.miou_ci),
               fpm(m["mdice"].mean, m["mdice"].sd), fpm(m["pixel_acc"].mean, m["pixel_acc"].sd),
               fpm(m["mean_class_acc"].mean, m["mean_class_acc"].sd),
               fpm(m["flooded_miou"].mean, m["flooded_miou"].sd)])
    t.csv_columns = ["model_id", "miou_mean", "miou_sd", "miou_ci_low", "miou_ci_high", "mdice_mean", "mdice_sd",
                     "pixel_acc_mean", "pixel_acc_sd", "mean_class_acc_mean", "mean_class_acc_sd",
                     "flooded_miou_mean", "flooded_miou_sd"]
    t.note = (f"mIoU dari confusion matrix gabungan {ta.n_images} foto test per run; CI = bootstrap {ta.resamples} "
              "resampel foto (persentil). Pixel accuracy didominasi kelas berpiksel banyak, jangan dibaca sendirian.")
    return t


def class_table(cfg: ProjectConfig, ta: TestAnalysis) -> Table:
    models = list(ta.models.values())
    comps = ta.comparisons
    cols = ["ID", "Kelas"] + [f"{s.model_id} IoU" for s in models] + \
        [f"Δ {ta.models[c.model_b].model_id}−{ta.models[c.model_a].model_id} [CI]" for c in comps]
    t = Table("T2_per_kelas", "IoU per kelas (rerata ± sd antar-seed) dan selisih antar-model", cols)
    for k, name in enumerate(cfg.classes.names):
        raw: list[Any] = [k, name]
        shown = [str(k), name]
        for s in models:
            raw += [s.class_iou_mean[k], s.class_iou_sd[k]]
            shown.append(fpm(s.class_iou_mean[k], s.class_iou_sd[k], 3))
        for c in comps:
            raw += [c.class_diff[k], c.class_diff_ci[0][k], c.class_diff_ci[1][k]]
            shown.append(f"{fsigned(c.class_diff[k], 3)} {fci(c.class_diff_ci[0][k], c.class_diff_ci[1][k], 3)}")
        t.add(raw, shown)
    t.note = ("Selisih per kelas dilaporkan deskriptif (PRD §9.2): CI bootstrap ditampilkan, tanpa klaim "
              "signifikansi per kelas.")
    csv_cols = ["class_id", "class_name"] + [f"{s.model_id}_{x}" for s in models for x in ("iou_mean", "iou_sd")] + \
        [f"{ta.models[c.model_b].model_id}_minus_{ta.models[c.model_a].model_id}_{x}" for c in comps
         for x in ("diff", "ci_low", "ci_high")]
    t.csv_columns = csv_cols
    return t


def stats_table(ta: TestAnalysis) -> Table:
    t = Table("T3_statistik", "Uji berpasangan antar-model (Wilcoxon per foto, koreksi Holm)",
              ["Perbandingan", "Jenis", "Δ mIoU gabungan [CI]", "Median Δ per foto", "Menang B / A / seri",
               "W", "p", "p Holm", "Signifikan", "r rank-biserial"])
    for c in ta.comparisons:
        a, b, x = ta.models[c.model_a], ta.models[c.model_b], c.test
        t.add([f"{b.model_id}-{a.model_id}", c.kind, c.miou_diff, c.miou_diff_ci[0], c.miou_diff_ci[1], x.median_diff,
               x.wins_b, x.wins_a, x.ties, x.statistic, x.pvalue, c.p_holm, c.significant, x.rank_biserial, x.method,
               x.n_nonzero],
              [f"{b.model_id} − {a.model_id}", KIND_LABEL.get(c.kind, c.kind),
               f"{fsigned(c.miou_diff)} {fci(*c.miou_diff_ci)}", fsigned(x.median_diff),
               f"{x.wins_b} / {x.wins_a} / {x.ties}", fnum(x.statistic, 1), fp(x.pvalue), fp(c.p_holm),
               "ya" if c.significant else "tidak", fsigned(x.rank_biserial, 3)])
    t.note = (f"Δ = model B − model A (positif = B lebih baik). Uji dua sisi pada mIoU per foto (rerata seed per foto), "
              f"n = {ta.n_images} foto; α = {ta.alpha} setelah koreksi Holm atas {len(ta.comparisons)} perbandingan. "
              "r: -1..1, proporsi peringkat selisih yang memihak B dikurangi yang memihak A.")
    t.csv_columns = ["comparison", "kind", "miou_diff", "ci_low", "ci_high", "median_image_diff", "wins_b",
                     "wins_a", "ties", "W", "p", "p_holm", "significant", "rank_biserial", "method", "n_nonzero"]
    return t


def efficiency_table(cfg: ProjectConfig, efficiency: list[dict[str, Any]] | None,
                     training: list[dict[str, Any]]) -> Table:
    accel = next((r["accel_device"] for r in (efficiency or []) if r.get("accel_device")), "")
    t = Table("T4_efisiensi", "Efisiensi (masukan 1 citra evaluasi) dan waktu latih",
              ["Model", "Parameter (juta)", "GFLOPs", "GMACs", f"Latensi {accel.upper() or 'akselerator'} (ms)",
               "Latensi CPU (ms)", "Waktu latih/run (jam)", "Detik/epoch"])
    eff = {r["model"]: r for r in (efficiency or [])}
    for model in cfg.base.experiment.models:
        mcfg = cfg.model(model)
        runs = [r for r in training if r["model"] == model and r.get("train_hours") is not None]
        hours = [r["train_hours"] for r in runs]
        spe = [r["seconds_per_epoch"] for r in runs]
        mean_h = sum(hours) / len(hours) if hours else float("nan")
        sd_h = (sum((h - mean_h) ** 2 for h in hours) / (len(hours) - 1)) ** 0.5 if len(hours) > 1 else float("nan")
        mean_spe = sum(spe) / len(spe) if spe else float("nan")
        e = eff.get(model)
        if e:
            g = lambda k: float(e[k])  # noqa: E731
            lat_a = f"{fnum(g('accel_ms_median'), 1)} [{fnum(g('accel_ms_p25'), 1)}–{fnum(g('accel_ms_p75'), 1)}]"
            lat_c = f"{fnum(g('cpu_ms_median'), 1)} [{fnum(g('cpu_ms_p25'), 1)}–{fnum(g('cpu_ms_p75'), 1)}]"
            raw_e = [int(e["parameters"]) / 1e6, g("gflops"), g("gmacs"), g("accel_ms_median"), g("cpu_ms_median")]
            shown_e = [fnum(int(e["parameters"]) / 1e6, 2), fnum(g("gflops"), 1), fnum(g("gmacs"), 1), lat_a, lat_c]
        else:
            raw_e = [float("nan")] * 5
            shown_e = ["–"] * 5
        t.add([mcfg.id, *raw_e, mean_h, sd_h, mean_spe],
              [f"{mcfg.id} {mcfg.display_name}", *shown_e, fpm(mean_h, sd_h, 2), fnum(mean_spe, 1)])
    t.note = ("Latensi = median [kuartil 25–75%] waktu satu prediksi, batch 1, setelah pemanasan. GFLOPs: 1 MAC = 2 FLOP. "
              "Waktu latih = rerata ± sd antar-seed (mencakup validasi tiap epoch).")
    t.csv_columns = ["model_id", "parameters_million", "gflops", "gmacs", "accel_ms_median", "cpu_ms_median",
                     "train_hours_mean", "train_hours_sd", "seconds_per_epoch_mean"]
    return t


def failure_table(cfg: ProjectConfig, ta: TestAnalysis, notes: dict[str, str] | None = None) -> Table:
    """T5; ``notes`` = dugaan penyebab per foto dari berkas penulis (``paths.failure_notes``)."""
    notes = notes or {}
    names = list(cfg.classes.names)
    t = Table("T5_kasus_gagal", "Foto test dengan mIoU terendah per model",
              ["Model", "Foto", "mIoU foto", "Kelas dominan (porsi)", "Tertukar terbesar (porsi foto)",
               "Dugaan penyebab"])
    for model, cases in ta.failure_cases.items():
        s = ta.models[model]
        for c in cases:
            t.add([s.model_id, c.stem, c.miou, names[c.dominant_id], c.dominant_share, names[c.pair_true],
                   names[c.pair_pred], c.pair_share, notes.get(c.stem, "")],
                  [s.model_id, c.stem, fnum(c.miou, 3), f"{names[c.dominant_id]} ({100 * c.dominant_share:.0f}%)",
                   f"{names[c.pair_true]} → {names[c.pair_pred]} ({100 * c.pair_share:.0f}%)", notes.get(c.stem, "(belum diisi)")])
    n_seeds = next(iter(ta.models.values())).class_iou.shape[0]
    t.note = (f"mIoU foto = rerata {n_seeds} seed; kelas yang ditebak tetapi tidak ada di label ikut dihitung "
              "(IoU 0), sehingga foto yang hanya berisi sedikit kelas mudah bernilai rendah. Dugaan penyebab = tafsiran "
              f"dari melihat G8, dibaca dari `{cfg.base.paths.failure_notes.name}` (bukan hasil hitungan).")
    t.csv_columns = ["model_id", "stem", "image_miou", "dominant_class", "dominant_share", "pair_true",
                     "pair_pred", "pair_share", "suspected_cause"]
    return t


def confused_table(cfg: ProjectConfig, ta: TestAnalysis) -> Table:
    names = list(cfg.classes.names)
    t = Table("T2b_tertukar", "Pasangan kelas paling sering tertukar (porsi piksel kelas label)",
              ["Model", "Label → tebakan", "Porsi", "Piksel"])
    for model, pairs in ta.confused_pairs.items():
        s = ta.models[model]
        for p in pairs:
            t.add([s.model_id, names[p.true_id], names[p.pred_id], p.share, p.pixels],
                  [s.model_id, f"{names[p.true_id]} → {names[p.pred_id]}", f"{100 * p.share:.1f}%", f"{p.pixels:,}"])
    t.csv_columns = ["model_id", "true_class", "pred_class", "share_of_true", "pixels"]
    return t


def data_table(cfg: ProjectConfig, class_stats: list[dict[str, Any]], split_counts: dict[str, int]) -> Table:
    splits = list(cfg.base.dataset.splits)
    t = Table("T6_data", "Jumlah foto per split dan porsi piksel per kelas",
              ["Kelas"] + [f"% piksel {s}" for s in splits])
    share = {(r["split"], int(r["class_id"])): float(r["pixel_fraction"]) for r in class_stats}
    t.add(["n_images", *[split_counts.get(s) for s in splits]],
          ["**Jumlah foto**", *[str(split_counts.get(s, "–")) for s in splits]])
    for k, name in enumerate(cfg.classes.names):
        vals = [share.get((s, k), float("nan")) for s in splits]
        t.add([name, *vals], [name, *[f"{100 * v:.2f}%" for v in vals]])
    t.csv_columns = ["class", *[f"pixel_fraction_{s}" for s in splits]]
    return t


def literature_table(cfg: ProjectConfig, literature: list[dict[str, Any]], ta: TestAnalysis | None,
                     split_counts: dict[str, int]) -> Table:
    """T7: angka FloodNet dari paper lain (``paths.literature``) di samping hasil penelitian ini.

    Baris penelitian ini memberi mIoU semua kelas dan mIoU tanpa kelas kelompok ``background`` (eksploratif),
    karena sebagian paper melaporkan FloodNet 9 kelas tanpa Background.
    """
    t = Table("T7_literatur", "Angka FloodNet di literatur vs penelitian ini (protokol TIDAK sama: lihat kolom)",
              ["Rujukan", "Model", "Kelas", "Split", "Input", "Dievaluasi di", "mIoU (%)", "Sumber angka", "Catatan"])
    for r in literature:
        miou = r["miou"]
        t.add([r[k] for k in ("ref", "model", "classes", "split", "input", "eval_split", "miou", "source", "note")],
              [str(r[k]) for k in ("ref", "model", "classes", "split", "input", "eval_split")]
              + ["–" if miou is None else f"{float(miou):.2f}", str(r["source"]), str(r["note"])])
    if ta is not None:
        bg = set(cfg.classes.ids_in_group("background"))
        keep = [i for i in range(cfg.classes.num_classes) if i not in bg]
        split = " / ".join(f"{split_counts.get(s, '?')}" for s in cfg.base.dataset.splits)
        size = f"crop {cfg.base.train.crop_size} dari {cfg.base.preprocess.cache_width}×{cfg.base.preprocess.cache_height}; " \
               f"uji {cfg.base.preprocess.cache_width}×{cfg.base.preprocess.cache_height}"
        n_seeds = len(next(iter(ta.models.values())).seeds)
        for s in ta.models.values():
            all_c = 100 * s.class_iou.mean(axis=1)
            sub = 100 * s.class_iou[:, keep].mean(axis=1)
            for n_cls, vals, note in ((cfg.classes.num_classes, all_c, f"rerata ± sd {n_seeds} seed"),
                                      (len(keep), sub, "tanpa Background, eksploratif (post-hoc)")):
                t.add(["ini", s.display_name, n_cls, f"resmi {split}", size, "test", float(vals.mean()), "T1/T2", note],
                      ["penelitian ini", s.display_name, str(n_cls), f"resmi ({split})", size, "test",
                       fpm(float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2), "T1/T2", note])
    t.note = ("Angka literatur dicatat dari paper (F7, lihat docs/KAJIAN_PUSTAKA.md) dan TIDAK sebanding langsung: "
              "jumlah kelas, split, resolusi, dan set evaluasi (val vs test) berbeda. Angka 'abstrak' = hanya abstrak "
              "yang terbaca.")
    t.csv_columns = ["ref", "model", "classes", "split", "input", "eval_split", "miou_percent", "source", "note"]
    return t


def write_table(table: Table, folder: Path) -> Path:
    """CSV memakai nama kolom mesin bila ada (``csv_columns``), selain itu judul kolom tampilan."""
    columns = table.csv_columns or table.columns
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{table.name}.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(table.rows)
    return path
