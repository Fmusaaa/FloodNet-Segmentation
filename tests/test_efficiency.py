"""Tes efisiensi F4 (PRD §9.3): hitungan FLOPs dibandingkan dengan hitungan tangan."""

from __future__ import annotations

import torch
from torch import nn

from floodnet_seg.evaluation.efficiency import FLOPS_PER_MAC, count_flops, measure_latency_ms


def test_count_flops_conv_hand_example() -> None:
    # Conv 3->4, kernel 3, tanpa padding, masukan 8x8 -> keluaran 4 x 6 x 6 = 144 nilai,
    # tiap nilai 3*3*3 = 27 MAC -> 3888 MAC = 7776 FLOP.
    conv = nn.Conv2d(3, 4, kernel_size=3, bias=False)
    assert count_flops(conv, torch.zeros(1, 3, 8, 8)) == 3888 * FLOPS_PER_MAC


def test_measure_latency_returns_timed_iterations() -> None:
    times = measure_latency_ms(nn.Identity(), torch.zeros(1), torch.device("cpu"), warmup_iters=2,
                               timed_iters=5, use_amp=False)
    assert times.shape == (5,) and (times >= 0).all()
