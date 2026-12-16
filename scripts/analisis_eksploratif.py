"""Analisis eksploratif pasca-review (PRD §20 v2.0) -> results/exploratory/eksploratif.json + EKSPLORATIF.md.

    python scripts/analisis_eksploratif.py            # semua (butuh GPU untuk ASPP & profil latensi)
    python scripts/analisis_eksploratif.py --no-gpu   # lewati bagian GPU (hasil lama dipertahankan bila ada)

Dibuat SETELAH hasil test terlihat: hanya membaca keluaran yang sudah ada atau menjalankan inferensi ulang
checkpoint terbaik; tidak melatih, tidak memilih apa pun, tidak mengubah PRD §17 maupun status H1-H5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floodnet_seg.config import load_config  # noqa: E402
from floodnet_seg.reporting import exploratory as ex  # noqa: E402
from floodnet_seg.reporting.results import collect_results  # noqa: E402

GPU_PARTS = ("aspp_zeroed_val", "latency")


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def derive(out: dict[str, Any]) -> None:
    """Besaran turunan untuk naskah (juga berlaku bila bagian GPU dipakai ulang dari hasil lama)."""
    lat = out.get("latency", {})
    for v in lat.values():
        if isinstance(v, dict) and "gflops_full" in v:
            v["gflops_decoder_share"] = v["gflops_decoder"] / v["gflops_full"]
    asp = out.get("aspp_zeroed_val", {})
    corrs = [v for k, v in asp.items() if k.endswith(".corr_min")]
    if corrs:
        asp["corr_min_all"] = min(corrs)
    ids = sorted({k.split(".")[0] for k in asp if k.endswith(".gain_mean")})
    if ids == ["M2", "M3"]:
        # M3 lebih dirugikan daripada M2 -> efek encoder (M2 - M3) bisa terlalu besar sebesar selisih ini
        asp["encoder_bias"] = asp["M3.gain_mean"] - asp["M2.gain_mean"]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-gpu", action="store_true", help="Lewati ASPP val & profil latensi.")
    args = parser.parse_args()

    cfg = load_config()
    xc = ex.load_exploratory_config(
        yaml.safe_load((ROOT / "configs" / "exploratory.yaml").read_text(encoding="utf-8")), ROOT)
    results = collect_results(cfg)
    if not results.test_complete:
        print("GAGAL: hasil test belum lengkap (jalankan `floodnet evaluate`).")
        return 1
    old = json.loads(xc.output.read_text(encoding="utf-8")) if xc.output.is_file() else {}

    out: dict[str, Any] = {}
    steps = [
        ("hierarchical", lambda: ex.hierarchical_bootstrap(cfg, results)),
        ("gt_only", lambda: ex.gt_only_sensitivity(cfg, results)),
        ("no_bg", lambda: ex.without_class(cfg, results, xc.background_class)),
        ("leakage", lambda: ex.leakage(cfg, results, xc)),
        ("native", lambda: ex.native_resolution(cfg, results, xc)),
        ("aspp_taps", lambda: ex.aspp_tap_coverage(cfg)),
        ("data", lambda: ex.data_facts(cfg)),
        ("convergence", lambda: ex.convergence(cfg, results)),
        ("aspp_zeroed_val", lambda: ex.aspp_zeroed_val(cfg, results, xc)),
        ("latency", lambda: ex.latency_profile(cfg, xc)),
    ]
    for name, fn in steps:
        if args.no_gpu and name in GPU_PARTS:
            if name in old:
                out[name] = old[name]
                print(f"[{name}] dilewati (--no-gpu), hasil lama dipakai")
            continue
        print(f"[{name}] menghitung...", flush=True)
        out[name] = fn()

    derive(out)
    xc.output.parent.mkdir(parents=True, exist_ok=True)
    xc.output.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["# Analisis eksploratif pasca-review (dibangun otomatis; jangan diedit manual)", "",
             "Dibuat setelah hasil test terlihat; tidak memilih apa pun dan tidak mengubah H1-H5 (PRD §20 v2.0).", "",
             "| Kunci | Nilai |", "|---|---|"]
    for k, v in flatten(out).items():
        lines.append(f"| `{k}` | {v:.6g} |" if isinstance(v, float) else f"| `{k}` | {v} |")
    xc.summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Ditulis: {xc.output.relative_to(ROOT)} dan {xc.summary.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
