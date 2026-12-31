"""Angka naskah (F8): semua nilai diambil dari CSV `floodnet report` atau dari `configs/`, tidak diketik tangan.

Naskah memakai placeholder ``{{KUNCI|format}}``, mis. ``{{T1.M2.miou_mean|pct2}}`` -> "70.31".
Kunci mentah:

- ``T1.<M>.<kolom>``, ``T4.<M>.<kolom>``: baris per model (M1, M2, M3) dari T1/T4.
- ``T2.<kelas>.<kolom>``: IoU per kelas; ``T3.<perbandingan>.<kolom>``: uji statistik (mis. ``T3.M2-M1.p_holm``).
- ``T6.<kelas>.<kolom>``: porsi piksel; ``T6.n_images.pixel_fraction_<split>`` = jumlah foto.
- ``T2b.<M>.<kelas benar>.<kelas tebakan>``: porsi piksel kelas benar yang tertebak sebagai kelas lain.
- ``T0.<M>.<kolom>``: rerata antar-seed status latih (epoch terbaik, mIoU val terbaik, jam latih).
- ``X.*``: nilai turunan (rasio efisiensi, porsi decoder/encoder, mIoU 9 kelas, ...), lihat :func:`derived`.
- ``C.<path>``: nilai konfigurasi, mis. ``C.base.train.max_epochs``.
- ``M.<M>.display``: nama model.
- ``L.<M>.{f2n,n2f}``: kebocoran piksel tergenang -> tidak tergenang dan sebaliknya (dari analisis test,
  lihat :func:`add_analysis_facts`).
- ``P.<M>...``: presisi, recall, F1 (makro dan per kelas) dari confusion matrix test, lihat :func:`add_analysis_facts`.
- ``S.<kunci>``: sistem & pengaturan pengukuran efisiensi (``results/efficiency/efficiency_info.json``).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from floodnet_seg.config import ProjectConfig


class FactError(KeyError):
    """Placeholder tidak dikenal atau format salah."""


def _num(text: str) -> Any:
    try:
        value = float(text)
    except ValueError:
        return {"True": True, "False": False}.get(text, text)
    return int(value) if value.is_integer() and "." not in text and "e" not in text.lower() else value


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(fh)]


@dataclass
class Facts:
    values: dict[str, Any] = field(default_factory=dict)
    cfg: ProjectConfig | None = None
    used: set[str] = field(default_factory=set)

    def raw(self, key: str) -> Any:
        if key.startswith("C."):
            obj: Any = self.cfg
            for part in key[2:].split("."):
                obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
            self.used.add(key)
            return obj
        if key not in self.values:
            raise FactError(f"Placeholder tidak dikenal: {key}")
        self.used.add(key)
        return self.values[key]


def load_facts(cfg: ProjectConfig, report_dir: Path, exploratory: Path | None = None) -> Facts:
    """Baca CSV laporan (wajib lengkap: jalankan `floodnet report` sesudah `floodnet evaluate`).

    ``exploratory``: JSON `scripts/analisis_eksploratif.py` (PRD §20 v2.0); kuncinya menjadi ``E.<jalur>``.
    """
    tdir = report_dir / "tables"
    v: dict[str, Any] = {}
    for name, key_col in (("T1_utama", "model_id"), ("T4_efisiensi", "model_id")):
        for row in read_csv(tdir / f"{name}.csv"):
            for col, val in row.items():
                v[f"{name[:2]}.{row[key_col]}.{col}"] = val
    for row in read_csv(tdir / "T2_per_kelas.csv"):
        for col, val in row.items():
            v[f"T2.{row['class_name']}.{col}"] = val
    for row in read_csv(tdir / "T3_statistik.csv"):
        for col, val in row.items():
            v[f"T3.{row['comparison']}.{col}"] = val
    for row in read_csv(tdir / "T6_data.csv"):
        for col, val in row.items():
            v[f"T6.{row['class']}.{col}"] = val
    for row in read_csv(tdir / "T2b_tertukar.csv"):
        v[f"T2b.{row['model_id']}.{row['true_class']}.{row['pred_class']}"] = row["share_of_true"]
    t0 = read_csv(tdir / "T0_status_run.csv")
    for mid in sorted({r["Model"] for r in t0}):
        rows = [r for r in t0 if r["Model"] == mid]
        for col, key in (("Epoch terbaik", "best_epoch"), ("mIoU val terbaik", "best_val_miou"),
                         ("Waktu latih (jam)", "train_hours"), ("Epoch", "epochs")):
            vals = [float(r[col]) for r in rows]
            v[f"T0.{mid}.{key}_mean"] = sum(vals) / len(vals)
            v[f"T0.{mid}.{key}_min"] = min(vals)
            v[f"T0.{mid}.{key}_max"] = max(vals)
        v[f"T0.{mid}.early_stopped"] = sum(r["Alasan berhenti"] == "early_stopping" for r in rows)
    v["T0.total_train_hours"] = sum(float(r["Waktu latih (jam)"]) for r in t0)
    v["T0.n_runs"] = len(t0)
    by_display = {m.display_name: m.id for m in cfg.models.values()}
    for m in cfg.models.values():
        v[f"M.{m.id}.display"] = m.display_name
    for row in read_csv(tdir / "T7_literatur.csv"):
        if row["ref"] == "ini" and row["model"] in by_display:
            v[f"X.{by_display[row['model']]}.miou{row['classes']}"] = float(row["miou_percent"]) / 100
    info_path = cfg.base.paths.results_root / "efficiency" / "efficiency_info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for k, val in {**info.get("system", {}), **info.get("settings", {})}.items():
            v[f"S.{k}"] = val
        v["S.cpu_threads"] = info.get("cpu_threads")
    if exploratory is not None:
        if not exploratory.is_file():
            raise FactError(f"{exploratory} belum ada: jalankan `python scripts/analisis_eksploratif.py`")
        v.update(_flatten(json.loads(exploratory.read_text(encoding="utf-8")), "E"))
    v.update(derived(v))
    return Facts(v, cfg)


def _flatten(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, val in d.items():
        key = f"{prefix}.{k}"
        out.update(_flatten(val, key) if isinstance(val, dict) else {key: val})
    return out


def derived(v: dict[str, Any]) -> dict[str, Any]:
    """Nilai turunan dari kunci mentah (rasio, porsi, selisih)."""
    out: dict[str, Any] = {}
    for col in ("parameters_million", "gflops", "accel_ms_median", "cpu_ms_median"):
        out[f"X.ratio_M2_M1.{col}"] = v[f"T4.M2.{col}"] / v[f"T4.M1.{col}"]
        out[f"X.ratio_M3_M1.{col}"] = v[f"T4.M3.{col}"] / v[f"T4.M1.{col}"]
    total = v["T3.M2-M1.miou_diff"]
    out["X.decoder_share"] = v["T3.M3-M1.miou_diff"] / total
    out["X.encoder_share"] = v["T3.M2-M3.miou_diff"] / total
    out["X.diff9.M2-M1"] = v["X.M2.miou9"] - v["X.M1.miou9"]
    out["X.diff9.M3-M1"] = v["X.M3.miou9"] - v["X.M1.miou9"]
    out["X.diff9.M2-M3"] = v["X.M2.miou9"] - v["X.M3.miou9"]
    for mid in ("M1", "M2", "M3"):
        out[f"X.{mid}.val_minus_test"] = v[f"T0.{mid}.best_val_miou_mean"] - v[f"T1.{mid}.miou_mean"]
        out[f"X.{mid}.fps_accel"] = 1000.0 / v[f"T4.{mid}.accel_ms_median"]
        out[f"X.{mid}.fps_cpu"] = 1000.0 / v[f"T4.{mid}.cpu_ms_median"]
    out["X.bg_share_of_gain"] = 1 - out["X.diff9.M2-M1"] / total
    return out


# --- format ---------------------------------------------------------------------------------------------------


def _decimal(text: str, lang: str) -> str:
    if lang != "id":
        return text
    return text.replace(",", "\u0000").replace(".", ",").replace("\u0000", ".")


def _minus(text: str) -> str:
    """Tanda minus tipografis (U+2212) untuk bilangan negatif, sama dengan "M2 − M1" di teks."""
    return "\u2212" + text[1:] if text.startswith("-") else text


def fmt(value: Any, spec: str, lang: str) -> str:
    """Format satu nilai. ``spec``: f0–f4, pct0–pct2 (×100), spct1/spct2 (bertanda), x2 (rasio "1.09×"),
    int (pemisah ribuan), p (nilai p), sci (1.2 × 10^-5), str, list ("a, b, c")."""
    if spec == "str":
        return str(value)
    if spec == "list":
        return ", ".join(str(x) for x in value)
    x = float(value)
    if math.isnan(x):
        return "–"
    if spec == "int":
        return _minus(_decimal(f"{int(round(x)):,}", lang))
    if spec.startswith("pct"):
        return _minus(_decimal(f"{100 * x:.{int(spec[3:])}f}", lang))
    if spec.startswith("spct"):
        return _minus(_decimal(f"{100 * x:+.{int(spec[4:])}f}", lang))
    if spec.startswith("sf"):
        return _minus(_decimal(f"{x:+.{int(spec[2:])}f}", lang))
    if spec.startswith("f"):
        return _minus(_decimal(f"{x:.{int(spec[1:])}f}", lang))
    if spec == "x2":
        return _decimal(f"{x:.2f}", lang) + "×"
    if spec == "p":
        return _decimal("< 0.001" if x < 0.001 else f"= {x:.3f}", lang)
    if spec == "sci":
        exp = math.floor(math.log10(abs(x))) if x else 0
        return _decimal(f"{x / 10 ** exp:.1f}", lang) + f" × 10^{exp}"
    raise FactError(f"Format tidak dikenal: {spec}")


def add_analysis_facts(facts: Facts, ta: Any, results: Any = None) -> None:
    """Tambah angka yang hanya ada di analisis test (``TestAnalysis``), bukan di CSV laporan.

    Bila ``results`` (``ExperimentResults``) diberikan, tambah juga presisi/recall/F1 (PRD §20 v2.2):
    ``P.<M>.{precision,recall,f1}_{mean,sd}`` = rerata makro per run, lalu rerata & sd atas seed;
    ``P.<M>.<kelas>.{precision,recall,f1}`` = rerata seed. Dihitung dari confusion matrix test yang sudah tersimpan.
    """
    if results is not None:
        _add_precision_recall(facts, ta, results)
    for model, leak in ta.flood_leak.items():
        mid = ta.models[model].model_id
        facts.values[f"L.{mid}.f2n"] = leak["flooded_to_non_flooded"]
        facts.values[f"L.{mid}.n2f"] = leak["non_flooded_to_flooded"]


def _add_precision_recall(facts: Facts, ta: Any, results: Any) -> None:
    import numpy as np

    from floodnet_seg.evaluation.metrics import metrics_from_confusion

    assert facts.cfg is not None
    names = facts.cfg.classes.names
    for model in results.models:
        mid = ta.models[model].model_id
        runs = [metrics_from_confusion(results.run(model, s).test.confusion) for s in results.seeds]
        for key, attr in (("precision", "precision"), ("recall", "recall"), ("f1", "dice")):
            per_class = np.stack([getattr(m, attr) for m in runs])      # S x C
            macro = np.nanmean(per_class, axis=1)
            facts.values[f"P.{mid}.{key}_mean"] = float(macro.mean())
            facts.values[f"P.{mid}.{key}_sd"] = float(macro.std(ddof=1))
            for name, value in zip(names, per_class.mean(axis=0), strict=True):
                facts.values[f"P.{mid}.{name}.{key}"] = float(value)
