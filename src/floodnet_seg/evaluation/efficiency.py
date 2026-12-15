"""Efisiensi model (PRD §9.3, H5): jumlah parameter, GFLOPs, dan latensi.

Kecepatan & ukuran model hanya ditentukan arsitekturnya, bukan nilai bobotnya. Karena itu model dibangun
dengan bobot acak (tanpa checkpoint, tanpa unduhan) dan diberi masukan nol berukuran citra evaluasi
(1024x768, batch 1). Data test tidak disentuh.

- **Parameter**: banyaknya bobot yang dilatih.
- **GFLOPs**: miliar operasi hitung untuk satu citra. Dihitung oleh ``torch.utils.flop_counter``
  dengan konvensi 1 perkalian-tambah (MAC) = 2 FLOP; GMACs = GFLOPs / 2 juga dicatat karena sebagian paper
  menyebut MAC sebagai "FLOPs". Penghitung ini hanya menghitung operasi utama (konvolusi, perkalian matriks);
  BatchNorm, aktivasi, dan interpolasi tidak ikut (porsinya kecil).
- **Latensi**: waktu satu prediksi (median dari ``timed_iters`` ulangan setelah ``warmup_iters`` pemanasan),
  di akselerator (GPU, dengan AMP seperti saat evaluasi) dan di CPU (float32).
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any

import numpy as np
import torch
from torch import nn

from floodnet_seg.config import ProjectConfig
from floodnet_seg.models.factory import build_model, count_parameters
from floodnet_seg.reporting.results import EFFICIENCY_CSV, EFFICIENCY_INFO, efficiency_dir
from floodnet_seg.training.predict import autocast
from floodnet_seg.utils.runtime import select_device, system_info

FLOPS_PER_MAC = 2  # konvensi torch.utils.flop_counter
_PERCENTILES = (25, 50, 75)  # kuartil bawah, median, kuartil atas latensi


@dataclass(frozen=True)
class EfficiencyRow:
    model: str
    model_id: str
    display_name: str
    parameters: int
    gflops: float
    gmacs: float
    input_height: int
    input_width: int
    batch_size: int
    accel_device: str               # "cuda" / "mps" / "" (tidak ada akselerator)
    accel_amp: bool
    accel_ms_p25: float
    accel_ms_median: float
    accel_ms_p75: float
    cpu_ms_p25: float
    cpu_ms_median: float
    cpu_ms_p75: float


def count_flops(model: nn.Module, x: torch.Tensor) -> int:
    """Total FLOP satu kali prediksi (1 MAC = 2 FLOP)."""
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)  # peringatan triton tidak relevan
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    return int(counter.get_total_flops())


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_latency_ms(model: nn.Module, x: torch.Tensor, device: torch.device, warmup_iters: int,
                       timed_iters: int, use_amp: bool) -> np.ndarray:
    """Waktu (ms) tiap prediksi; perangkat ditunggu selesai sebelum & sesudah tiap ulangan."""
    model.eval()
    times = []
    with torch.no_grad(), autocast(device, use_amp):
        for _ in range(warmup_iters):
            model(x)
        _synchronize(device)
        for _ in range(timed_iters):
            start = time.perf_counter()
            model(x)
            _synchronize(device)
            times.append((time.perf_counter() - start) * 1000.0)
    return np.asarray(times)


def _quartiles(values: np.ndarray) -> tuple[float, float, float]:
    p25, p50, p75 = np.percentile(values, _PERCENTILES)
    return float(p25), float(p50), float(p75)


def measure_model(cfg: ProjectConfig, model_name: str, accel: torch.device | None,
                  log: Callable[[str], None] = print) -> EfficiencyRow:
    """Ukur satu model di akselerator (bila ada) dan CPU."""
    ef, pp = cfg.base.efficiency, cfg.base.preprocess
    mcfg = cfg.model(model_name)
    model = build_model(mcfg, cfg.classes.num_classes, pretrained=False)
    x_cpu = torch.zeros(ef.batch_size, 3, pp.cache_height, pp.cache_width)
    params = count_parameters(model)
    flops = count_flops(model, x_cpu) / ef.batch_size
    use_amp = False
    accel_q = (float("nan"),) * 3
    if accel is not None:
        use_amp = cfg.base.train.amp and accel.type == "cuda"
        torch.backends.cudnn.benchmark = cfg.base.train.cudnn_benchmark
        model.to(accel)
        accel_q = _quartiles(measure_latency_ms(model, x_cpu.to(accel), accel, ef.warmup_iters,
                                                ef.timed_iters, use_amp))
        model.to("cpu")
        if accel.type == "cuda":
            torch.cuda.empty_cache()
    cpu_q = _quartiles(measure_latency_ms(model, x_cpu, torch.device("cpu"), ef.warmup_iters,
                                          ef.timed_iters, use_amp=False))
    row = EfficiencyRow(
        model=model_name, model_id=mcfg.id, display_name=mcfg.display_name, parameters=params,
        gflops=flops / 1e9, gmacs=flops / FLOPS_PER_MAC / 1e9, input_height=pp.cache_height,
        input_width=pp.cache_width, batch_size=ef.batch_size, accel_device=accel.type if accel else "",
        accel_amp=use_amp, accel_ms_p25=accel_q[0], accel_ms_median=accel_q[1], accel_ms_p75=accel_q[2],
        cpu_ms_p25=cpu_q[0], cpu_ms_median=cpu_q[1], cpu_ms_p75=cpu_q[2],
    )
    accel_txt = f"{row.accel_device} {row.accel_ms_median:.1f} ms, " if accel else ""
    log(f"{mcfg.id} {model_name}: {params / 1e6:.2f} jt parameter, {row.gflops:.1f} GFLOPs, "
        f"latensi median {accel_txt}CPU {row.cpu_ms_median:.1f} ms")
    return row


def run_efficiency(cfg: ProjectConfig, log: Callable[[str], None] = print) -> list[EfficiencyRow]:
    """Ukur semua model di ``experiment.models``; tulis ``efficiency.csv`` dan ``efficiency_info.json``."""
    device = select_device()
    accel = device if device.type != "cpu" else None
    ef = cfg.base.efficiency
    log(f"Efisiensi: masukan {ef.batch_size}x3x{cfg.base.preprocess.cache_height}x{cfg.base.preprocess.cache_width}, "
        f"{ef.warmup_iters} pemanasan + {ef.timed_iters} ulangan; akselerator: {accel.type if accel else 'tidak ada'}; "
        f"CPU {torch.get_num_threads()} thread")
    rows = [measure_model(cfg, name, accel, log) for name in cfg.base.experiment.models]
    out_dir = efficiency_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in fields(EfficiencyRow)]
    tmp = out_dir / (EFFICIENCY_CSV + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    tmp.replace(out_dir / EFFICIENCY_CSV)
    info: dict[str, Any] = {
        "measured": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash,
        "settings": asdict(ef),
        "cpu_threads": torch.get_num_threads(),
        "flop_convention": f"1 MAC = {FLOPS_PER_MAC} FLOP (torch.utils.flop_counter)",
        "system": system_info(device),
    }
    (out_dir / EFFICIENCY_INFO).write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Efisiensi ditulis ke {out_dir}")
    return rows
