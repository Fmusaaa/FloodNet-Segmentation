"""Tes analisis eksploratif pasca-review dan pemuatan fakta E.*."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from floodnet_seg.config import DEFAULT_CONFIG_DIR, load_config
from floodnet_seg.paper.facts import _flatten
from floodnet_seg.reporting.exploratory import _multisets, aspp_tap_coverage, load_exploratory_config

ROOT = DEFAULT_CONFIG_DIR.parent


def test_exploratory_config_loads() -> None:
    data = yaml.safe_load((DEFAULT_CONFIG_DIR / "exploratory.yaml").read_text(encoding="utf-8"))
    ex = load_exploratory_config(data, ROOT)
    assert ex.output.suffix == ".json"
    assert list(ex.near_duplicate_hamming) == sorted(ex.near_duplicate_hamming)
    cfg = load_config(DEFAULT_CONFIG_DIR)
    names = {c.name for c in cfg.classes.classes}
    assert set(ex.small_classes) <= names and ex.background_class in names
    assert set(ex.aspp_models) <= set(cfg.base.experiment.models)


def test_aspp_tap_coverage_matches_geometry() -> None:
    """Tap luar-pusat konvolusi 3x3 berdilatasi r pada peta n: di dalam peta hanya bila r < n."""
    cfg = load_config(DEFAULT_CONFIG_DIR)
    out = aspp_tap_coverage(cfg)
    crop, stride = cfg.base.train.crop_size, out["output_stride"]
    assert out["feature_train_h"] == crop // stride
    assert out["feature_eval_h"] == cfg.base.preprocess.cache_height // stride
    for split in ("train", "eval"):
        h, w = out[f"feature_{split}_h"], out[f"feature_{split}_w"]
        r = out["max_rate"]
        ph, pw = max(0, h - r) / h, max(0, w - r) / w
        assert out[f"{split}_rmax"] == pytest.approx((2 * ph + 2 * pw + 4 * ph * pw) / 8)
        assert 0.0 <= out[f"{split}_rmax"] <= 1.0
    # porsi tap di dalam peta tidak pernah naik ketika laju dilasi naik
    rates = sorted(int(k.split("_r")[1]) for k in out if k.startswith("train_r") and k[7:].isdigit())
    vals = [out[f"train_r{r}"] for r in rates]
    assert vals == sorted(vals, reverse=True)


def test_multisets_counts_seed_resamples() -> None:
    assert _multisets(1) == 1
    assert _multisets(3) == 10          # {aaa, aab, ..., abc}: C(5, 3)


def test_flatten_nested_json_keys() -> None:
    flat = _flatten({"a": {"M2-M1": {"diff": 0.5}, "n": 3}, "b": "x"}, "E")
    assert flat == {"E.a.M2-M1.diff": 0.5, "E.a.n": 3, "E.b": "x"}


def test_local_authors_optional(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("build_paper", ROOT / "scripts" / "build_paper.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.load_local_authors(tmp_path / "tidak_ada.yaml") == {}
    path = tmp_path / "penulis.yaml"
    path.write_text(yaml.safe_dump({"authors": "A^1^", "contact": "x", "lain": 1}), encoding="utf-8")
    assert mod.load_local_authors(path) == {"authors": "A^1^", "contact": "x"}


def test_exploratory_output_is_json_serialisable_when_present() -> None:
    data = yaml.safe_load((DEFAULT_CONFIG_DIR / "exploratory.yaml").read_text(encoding="utf-8"))
    path = ROOT / data["output"]
    if not path.exists():
        pytest.skip("analisis eksploratif belum dijalankan")
    out = json.loads(path.read_text(encoding="utf-8"))
    assert {"hierarchical", "gt_only", "no_bg", "leakage", "aspp_taps", "data", "convergence"} <= set(out)


def test_fmt_uses_typographic_minus() -> None:
    from floodnet_seg.paper.facts import fmt
    assert fmt(-0.0056, "spct2", "en") == "−0.56"
    assert fmt(-0.0056, "spct2", "id") == "−0,56"
    assert fmt(0.0463, "spct2", "en") == "+4.63"
    assert fmt(-1.5, "f1", "en") == "−1.5"


def test_clean_cpu_name() -> None:
    from floodnet_seg.paper.tables import _clean_cpu
    assert _clean_cpu("13th Gen Intel(R) Core(TM) i7-13650HX") == "Intel Core i7-13650HX"
    assert _clean_cpu("AMD Ryzen 7 5800H") == "AMD Ryzen 7 5800H"


def test_paper_figure_limits_in_config() -> None:
    rules = yaml.safe_load((DEFAULT_CONFIG_DIR / "paper.yaml").read_text(encoding="utf-8"))["manuscript"]
    assert rules["figure_render_dpi"] >= rules["figure_dpi"]
    assert 0 < rules["figure_max_height_mm"] < 257          # bidang teks A4 dengan margin 20 mm
