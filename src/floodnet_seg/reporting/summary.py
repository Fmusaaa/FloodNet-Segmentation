"""`floodnet report`: bangun ulang seluruh laporan dari hasil mentah (aturan keras #6). Tanpa PyTorch.

Keluaran di ``<results_root>/report/``: ``RINGKASAN.md``, ``tables/*.csv``, ``figures/*.png``.
Folder itu dihapus lalu dibuat ulang setiap kali; hasil mentah (``runs/``) tidak pernah disentuh.

Bagian yang butuh test (T1-T3, T5, G3, G4, G6-G8, jawaban H1-H4) baru muncul setelah SEMUA run
dievaluasi (`floodnet evaluate`). Sebelumnya laporan tetap bisa dibangun: status run, kurva latih (G5),
data (T6, G2), dan efisiensi (T4, H5).

Aturan jawaban hipotesis ditulis di sini SEBELUM test dilihat (PRD §2.3, §17):
- H1 (DeepLabV3+-R50 >= U-Net-R34): dari uji Wilcoxon perbandingan utama setelah Holm. Signifikan dan
  memihak DeepLabV3+-R50 -> didukung; signifikan memihak U-Net -> tidak didukung; tidak signifikan ->
  tidak ada perbedaan yang terbukti.
- H2 (efek decoder < selisih M1-M2): bootstrap |Δ(M3-M1)| - |Δ(M2-M1)|; CI seluruhnya < 0 -> didukung,
  seluruhnya > 0 -> tidak didukung, memuat 0 -> tidak dapat disimpulkan. Deskriptif (di luar keluarga Holm).
- H3 (U-Net unggul di kelas kecil): selisih IoU U-Net - tiap DeepLabV3+ pada kelas kelompok
  ``small_object``; semua positif -> konsisten, sebagian -> sebagian, tidak ada -> tidak konsisten. Deskriptif.
- H4 (kelas tersulit: kelas kecil + kelas tergenang): berapa dari kelas yang diduga sulit masuk K kelas
  ber-IoU terendah (K = banyaknya kelas yang diduga); semua -> didukung, >= setengah -> sebagian.
- H5 (DeepLabV3+-R50 lebih berat & lambat): parameter, GFLOPs, latensi akselerator & CPU; semua lebih
  besar -> didukung, sebagian -> sebagian.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from floodnet_seg.config import ProjectConfig
from floodnet_seg.evaluation.stats import percentile_ci
from floodnet_seg.reporting import figures, tables
from floodnet_seg.reporting.analysis import (
    FLOODED_GROUP,
    KIND_DECODER,
    KIND_MAIN,
    SMALL_OBJECT_GROUP,
    ComparisonResult,
    TestAnalysis,
    analyze_test,
    training_rows,
)
from floodnet_seg.reporting.results import ExperimentResults, collect_results, read_failure_notes, read_literature

REPORT_DIRNAME = "report"
SUMMARY_NAME = "RINGKASAN.md"
UNET_ARCHITECTURE = "Unet"  # nama kelas smp untuk U-Net (dipakai mengenali model U-Net untuk H1, H3, H5)


@dataclass
class ReportResult:
    folder: Path
    summary: Path
    tables: list[Path] = field(default_factory=list)
    figures: list[Path] = field(default_factory=list)
    test_complete: bool = False


@dataclass(frozen=True)
class Verdict:
    hypothesis: str
    status: str      # didukung / tidak didukung / sebagian / tidak dapat disimpulkan / menunggu ...
    detail: str


def report_dir(cfg: ProjectConfig) -> Path:
    return cfg.base.paths.results_root / REPORT_DIRNAME


# --- Hipotesis -----------------------------------------------------------------------------------
def _find(ta: TestAnalysis, kind: str) -> ComparisonResult | None:
    return next((c for c in ta.comparisons if c.kind == kind), None)


def _unet_and_other(cfg: ProjectConfig, comp: ComparisonResult) -> tuple[str, str] | None:
    """(model U-Net, model pembanding) dari satu perbandingan; None bila tidak ada tepat satu U-Net."""
    a_unet = cfg.model(comp.model_a).architecture == UNET_ARCHITECTURE
    b_unet = cfg.model(comp.model_b).architecture == UNET_ARCHITECTURE
    if a_unet == b_unet:
        return None
    return (comp.model_a, comp.model_b) if a_unet else (comp.model_b, comp.model_a)


def verdict_h1(cfg: ProjectConfig, ta: TestAnalysis) -> Verdict:
    comp = _find(ta, KIND_MAIN)
    pair = _unet_and_other(cfg, comp) if comp else None
    if comp is None or pair is None:
        return Verdict("H1", "tidak dapat dihitung", "Perbandingan utama U-Net vs DeepLabV3+ tidak ada di config.")
    unet, other = pair
    sign = 1 if comp.model_b == other else -1          # arah "other - unet"
    r, diff = sign * comp.test.rank_biserial, sign * comp.miou_diff
    lo, hi = sorted((sign * comp.miou_diff_ci[0], sign * comp.miou_diff_ci[1]))
    u, o = ta.models[unet], ta.models[other]
    detail = (f"{o.model_id} − {u.model_id}: Δ mIoU gabungan {tables.fsigned(diff)} {tables.fci(lo, hi)}; "
              f"Wilcoxon per foto p Holm = {tables.fp(comp.p_holm)}, r = {r:+.3f}.")
    if comp.significant and r > 0:
        status = "didukung"
    elif comp.significant and r < 0:
        status = "tidak didukung (U-Net lebih tinggi secara signifikan)"
    else:
        status = "tidak ada perbedaan yang terbukti"
    if comp.significant and np.sign(diff) != np.sign(r):
        detail += " Catatan: arah mIoU gabungan berbeda dari arah per foto; baca keduanya."
    return Verdict("H1", status, detail)


def verdict_h2(ta: TestAnalysis) -> Verdict:
    main, dec = _find(ta, KIND_MAIN), _find(ta, KIND_DECODER)
    if main is None or dec is None:
        return Verdict("H2", "tidak dapat dihitung", "Perbandingan utama atau efek decoder tidak ada di config.")
    total = ta.boot_miou[main.model_b] - ta.boot_miou[main.model_a]
    decoder = ta.boot_miou[dec.model_b] - ta.boot_miou[dec.model_a]
    stat = np.abs(decoder) - np.abs(total)
    lo, hi = percentile_ci(stat, ta.alpha)
    point = abs(dec.miou_diff) - abs(main.miou_diff)
    if hi < 0:
        status = "didukung"
    elif lo > 0:
        status = "tidak didukung"
    else:
        status = "tidak dapat disimpulkan"
    m = ta.models
    detail = (f"|Δ decoder ({m[dec.model_b].model_id}−{m[dec.model_a].model_id})| − "
              f"|Δ total ({m[main.model_b].model_id}−{m[main.model_a].model_id})| = {point:+.4f} "
              f"{tables.fci(lo, hi)} (bootstrap, deskriptif).")
    enc = next((c for c in ta.comparisons if c is not main and c is not dec), None)
    if enc is not None:
        detail += (f" Uraian: Δ total {main.miou_diff:+.4f} = decoder {dec.miou_diff:+.4f} + encoder "
                   f"{enc.miou_diff:+.4f} ({m[enc.model_b].model_id}−{m[enc.model_a].model_id}).")
    return Verdict("H2", status, detail)


def verdict_h3(cfg: ProjectConfig, ta: TestAnalysis) -> Verdict:
    small = cfg.classes.ids_in_group(SMALL_OBJECT_GROUP)
    unets = [m for m in ta.models if cfg.model(m).architecture == UNET_ARCHITECTURE]
    others = [m for m in ta.models if m not in unets]
    if not small or len(unets) != 1 or not others:
        return Verdict("H3", "tidak dapat dihitung", "Butuh tepat satu model U-Net dan kelas kelompok small_object.")
    unet = unets[0]
    names = cfg.classes.names
    parts, positive, total = [], 0, 0
    for k in small:
        for other in others:
            d = ta.boot_class[unet][:, k] - ta.boot_class[other][:, k]
            lo, hi = percentile_ci(d, ta.alpha)
            point = ta.models[unet].class_iou_mean[k] - ta.models[other].class_iou_mean[k]
            positive += point > 0
            total += 1
            parts.append(f"{names[k]} {ta.models[unet].model_id}−{ta.models[other].model_id} "
                         f"{point:+.3f} {tables.fci(lo, hi, 3)}")
    status = "konsisten" if positive == total else ("tidak konsisten" if positive == 0 else "sebagian")
    return Verdict("H3", status, f"Selisih IoU (deskriptif): {'; '.join(parts)}.")


def verdict_h4(cfg: ProjectConfig, ta: TestAnalysis) -> Verdict:
    expected = sorted(set(cfg.classes.ids_in_group(SMALL_OBJECT_GROUP)) | set(cfg.classes.ids_in_group(FLOODED_GROUP)))
    names = cfg.classes.names
    mean_iou = np.nanmean([m.class_iou_mean for m in ta.models.values()], axis=0)
    order = [int(i) for i in np.argsort(np.nan_to_num(mean_iou, nan=np.inf), kind="stable")]
    k = len(expected)
    hit = [c for c in expected if c in order[:k]]
    status = "didukung" if len(hit) == k else ("sebagian" if 2 * len(hit) >= k else "tidak didukung")
    ranking = ", ".join(f"{names[c]} {mean_iou[c]:.3f}" for c in order)
    detail = (f"Kelas yang diduga sulit: {', '.join(names[c] for c in expected)}; {len(hit)} dari {k} masuk {k} "
              f"kelas ber-IoU terendah (rerata semua model). Urutan IoU dari terendah: {ranking}.")
    leak = [f"{ta.models[m].model_id}: tergenang→tidak {100 * v['flooded_to_non_flooded']:.1f}%, "
            f"tidak→tergenang {100 * v['non_flooded_to_flooded']:.1f}%" for m, v in ta.flood_leak.items()]
    detail += " Kebocoran kelompok (porsi piksel): " + "; ".join(leak) + "."
    return Verdict("H4", status, detail)


def verdict_h5(cfg: ProjectConfig, efficiency: list[dict[str, Any]] | None) -> Verdict:
    if not efficiency:
        return Verdict("H5", "menunggu `floodnet efficiency`", "Efisiensi belum diukur.")
    main = next(((a, b) for a, b in cfg.base.stats.comparisons
                 if {cfg.model(a).role, cfg.model(b).role} == {"main"}), None)
    eff = {r["model"]: r for r in efficiency}
    if main is None or not all(m in eff for m in main):
        return Verdict("H5", "tidak dapat dihitung", "Model utama tidak ada di hasil efisiensi.")
    a, b = main
    unet, other = (a, b) if cfg.model(a).architecture == UNET_ARCHITECTURE else (b, a)
    keys = [("parameters", "parameter"), ("gflops", "GFLOPs"), ("accel_ms_median", "latensi akselerator"),
            ("cpu_ms_median", "latensi CPU")]
    parts, heavier, counted = [], 0, 0
    for key, label in keys:
        x_u, x_o = float(eff[unet][key]), float(eff[other][key])
        if math.isnan(x_u) or math.isnan(x_o):
            continue
        counted += 1
        heavier += x_o > x_u
        parts.append(f"{label} {x_o / x_u:.2f}×")
    status = "didukung" if heavier == counted else ("tidak didukung" if heavier == 0 else "sebagian")
    return Verdict("H5", status, f"{cfg.model(other).id} dibanding {cfg.model(unet).id}: " + ", ".join(parts) + ".")


# --- Penulisan -----------------------------------------------------------------------------------
def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body.rstrip()}\n\n"


def _rel(path: Path, folder: Path) -> str:
    return path.relative_to(folder).as_posix()


def build_report(cfg: ProjectConfig, log: Callable[[str], None] = print) -> ReportResult:
    """Bangun ulang laporan dari hasil mentah; kembalikan daftar berkas yang dibuat."""
    folder = report_dir(cfg)
    if folder.exists():
        shutil.rmtree(folder)  # laporan selalu dibangun dari nol (hasil mentah ada di runs/, tidak disentuh)
    tdir, fdir = folder / "tables", folder / "figures"
    results: ExperimentResults = collect_results(cfg)
    out = ReportResult(folder=folder, summary=folder / SUMMARY_NAME, test_complete=results.test_complete)
    lang = "id"
    md: list[str] = []
    figs: dict[str, Path] = {}

    train = training_rows(cfg, results)
    t0 = tables.training_table(train)
    out.tables.append(tables.write_table(t0, tdir))
    md.append(_section("1. Status run dan pelatihan", t0.markdown()))
    if any(r.history for r in results.runs.values()):
        figs["G5"] = figures.training_curves(cfg, results, fdir / "G5_kurva_latih.png", lang)

    ta: TestAnalysis | None = None
    if results.test_complete:
        ta = analyze_test(cfg, results)
        t1, t2, t2b, t3, t5 = (tables.main_table(ta), tables.class_table(cfg, ta), tables.confused_table(cfg, ta),
                               tables.stats_table(ta), tables.failure_table(cfg, ta, read_failure_notes(cfg)))
        out.tables += [tables.write_table(t, tdir) for t in (t1, t2, t2b, t3, t5)]
        figs["G3"] = figures.class_iou(cfg, ta, fdir / "G3_iou_per_kelas.png", lang)
        figs["G4"] = figures.confusion_matrices(cfg, ta, fdir / "G4_confusion.png", lang)
        figs["G6"] = figures.examples(cfg, ta, fdir / "G6_contoh_prediksi.png", lang)
        for model in ta.models:
            figs[f"G8 {ta.models[model].model_id}"] = figures.failures(
                cfg, ta, model, fdir / f"G8_kasus_gagal_{ta.models[model].model_id}.png", lang)
        md.append(_section("2. Hasil utama (T1)", t1.markdown() +
                           f"\nCara membaca: mIoU = rata-rata IoU {cfg.classes.num_classes} kelas; ± = sd antar {len(results.seeds)} seed "
                           "(seberapa goyah hasil "
                           "bila training diulang); CI = rentang mIoU bila foto test-nya sedikit berbeda."))
        md.append(_section("3. Uji statistik antar-model (T3)", t3.markdown() +
                           "\nCara membaca: 'Signifikan = ya' berarti selisih per foto kecil kemungkinannya kebetulan "
                           "(p Holm < α). Signifikan belum tentu besar: lihat Δ dan r."))
        md.append(_section("4. IoU per kelas (T2) dan kelas yang tertukar (T2b)", t2.markdown() + "\n" + t2b.markdown()))
        md.append(_section("6. Kasus gagal (T5)", t5.markdown()))
    else:
        pending = "Belum ada hasil test lengkap. Jalankan `floodnet evaluate` setelah semua run dilatih."
        md.append(_section("2–4, 6. Hasil test", pending))

    t4 = tables.efficiency_table(cfg, results.efficiency, train)
    out.tables.append(tables.write_table(t4, tdir))
    eff_note = "" if results.efficiency else "\nEfisiensi belum diukur: jalankan `floodnet efficiency`.\n"
    md.insert(len(md) - (1 if ta else 0), _section("5. Efisiensi (T4)", t4.markdown() + eff_note))
    if ta is not None and results.efficiency:
        figs["G7"] = figures.accuracy_latency(cfg, ta, results.efficiency, fdir / "G7_akurasi_latensi.png", lang)

    verdicts = [verdict_h5(cfg, results.efficiency)]
    if ta is not None:
        verdicts = [verdict_h1(cfg, ta), verdict_h2(ta), verdict_h3(cfg, ta), verdict_h4(cfg, ta)] + verdicts
    lines = ["| Hipotesis | Status | Rincian |", "|---|---|---|"] + \
        [f"| {v.hypothesis} | **{v.status}** | {v.detail} |" for v in verdicts]
    if ta is None:
        lines.append("| H1–H4 | menunggu `floodnet evaluate` | – |")
    md.append(_section("7. Jawaban hipotesis (aturan ditetapkan sebelum test, lihat docstring `reporting/summary.py`)",
                       "\n".join(lines) + "\n\nH2–H4 deskriptif; hanya H1 (dan T3) yang memakai uji signifikansi."))

    if results.class_stats:
        t6 = tables.data_table(cfg, results.class_stats, results.split_counts)
        out.tables.append(tables.write_table(t6, tdir))
        figs["G2"] = figures.class_distribution(cfg, results.class_stats, fdir / "G2_distribusi_kelas.png", lang)
        md.append(_section("8. Data (T6)", t6.markdown()))

    literature = read_literature(cfg)
    if literature or ta is not None:
        t7 = tables.literature_table(cfg, literature, ta, results.split_counts)
        out.tables.append(tables.write_table(t7, tdir))
        md.append(_section("8b. Literatur FloodNet (T7)", t7.markdown()))

    out.figures = list(figs.values())
    fig_lines = "\n".join(f"- {key}: [`{_rel(p, folder)}`]({_rel(p, folder)})" for key, p in sorted(figs.items()))
    md.append(_section("9. Grafik", (fig_lines or "Belum ada grafik.") +
                       "\n\nG1 (diagram arsitektur) dibuat bersama naskah (F8); T7 (pembanding literatur) di F7."))

    head = (f"# Ringkasan Hasil Eksperimen FloodNet\n\n"
            f"> Dibuat otomatis oleh `floodnet report`. Jangan diedit manual; jalankan ulang perintahnya.\n"
            f"> Waktu: {datetime.now().astimezone().isoformat(timespec='seconds')} · hash konfigurasi "
            f"`{cfg.config_hash[:12]}` · test lengkap: {'ya' if results.test_complete else 'belum'}\n\n")
    folder.mkdir(parents=True, exist_ok=True)
    out.summary.write_text(head + "".join(md), encoding="utf-8")
    log(f"Laporan: {out.summary} ({len(out.tables)} tabel, {len(out.figures)} grafik; "
        f"test lengkap: {'ya' if results.test_complete else 'belum'})")
    return out
