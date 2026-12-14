"""Tes loss CE + Dice (PRD §11.1 `test_losses`): benar pada contoh kecil, ignore_index diabaikan."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from floodnet_seg.models.losses import CeDiceLoss

IGNORE = 255


def _loss(smooth: float = 0.0) -> CeDiceLoss:
    return CeDiceLoss(num_classes=3, ignore_index=IGNORE, ce_weight=1.0, dice_weight=1.0, dice_smooth=smooth)


def test_hand_computed_example() -> None:
    """Dua piksel, tiga kelas. Dihitung manual lalu dibandingkan."""
    logits = torch.tensor([[[[2.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]])  # (1, 3, 1, 2)
    target = torch.tensor([[[0, 1]]])
    total, parts = _loss()(logits, target)
    p = logits.softmax(dim=1)[0, :, 0, :]  # (3 kelas, 2 piksel)
    ce = -(math.log(p[0, 0]) + math.log(p[1, 1])) / 2
    dice0 = 2 * p[0, 0] / (p[0].sum() + 1)
    dice1 = 2 * p[1, 1] / (p[1].sum() + 1)
    dice_loss = 1 - (dice0 + dice1) / 2  # kelas 2 tidak ada di label -> tidak dirata-rata
    assert math.isclose(parts["ce"].item(), ce, rel_tol=1e-6)
    assert math.isclose(parts["dice"].item(), float(dice_loss), rel_tol=1e-6)
    assert math.isclose(total.item(), ce + float(dice_loss), rel_tol=1e-6)


def test_ce_part_matches_pytorch() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 5, 5)
    target = torch.randint(0, 3, (2, 5, 5))
    _, parts = _loss()(logits, target)
    assert torch.isclose(parts["ce"], F.cross_entropy(logits, target))


def test_perfect_prediction_gives_near_zero_loss() -> None:
    target = torch.tensor([[[0, 1], [2, 1]]])
    logits = F.one_hot(target, 3).permute(0, 3, 1, 2).float() * 50
    total, _ = _loss()(logits, target)
    assert total.item() < 1e-4


def test_ignored_pixels_have_no_effect() -> None:
    torch.manual_seed(1)
    logits = torch.randn(1, 3, 4, 4)
    target = torch.randint(0, 3, (1, 4, 4))
    target[0, :2] = IGNORE
    changed = logits.clone()
    changed[0, :, :2] = torch.randn(3, 2, 4) * 10  # ubah logit HANYA di piksel yang diabaikan
    a, _ = _loss(1.0)(logits, target)
    b, _ = _loss(1.0)(changed, target)
    assert torch.isclose(a, b)


def test_all_ignored_returns_zero_and_backward_works() -> None:
    logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    target = torch.full((1, 2, 2), IGNORE)
    total, parts = _loss()(logits, target)
    total.backward()
    assert total.item() == 0.0 and parts["dice"].item() == 0.0
    assert logits.grad is not None and torch.all(logits.grad == 0)
