"""Loss Cross Entropy + Dice multikelas dengan ``ignore_index`` (PRD §7.1).

- Cross Entropy (CE) menilai setiap piksel: seberapa yakin model pada kelas yang benar.
  Rata-rata atas piksel, jadi kelas besar (Grass) paling berpengaruh.
- Dice menilai tumpang-tindih per KELAS lalu dirata-rata antar-kelas, jadi kelas kecil
  (Vehicle, Pool) berbobot sama dengan kelas besar. Ini menyeimbangkan CE.

Piksel ber-label ``ignore_index`` (padding augmentasi) tidak ikut dihitung sama sekali.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class CeDiceLoss(nn.Module):
    """``ce_weight * CE + dice_weight * (1 - Dice)``.

    Dice dihitung per kelas atas seluruh batch dari peluang softmax ("soft Dice"),
    lalu dirata-rata hanya atas kelas yang ADA di label batch itu. Kelas yang tidak
    muncul tidak dihitung, agar tidak memberi nilai sempurna/buruk yang semu.
    """

    def __init__(self, num_classes: int, ignore_index: int, ce_weight: float, dice_weight: float,
                 dice_smooth: float) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice_smooth = dice_smooth

    def forward(self, logits: Tensor, target: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Args:
            logits: (B, C, H, W) keluaran model.
            target: (B, H, W) ID kelas (int64), boleh berisi ``ignore_index``.

        Returns:
            (loss total, {"ce": ..., "dice": ...}) untuk dicatat.
        """
        logits = logits.float()  # hitung loss di float32 walau model berjalan dengan AMP float16
        valid = target != self.ignore_index
        if not bool(valid.any()):
            zero = logits.sum() * 0.0  # tetap terhubung ke graf agar backward aman
            return zero, {"ce": zero.detach(), "dice": zero.detach()}

        ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index)

        probs = logits.softmax(dim=1)
        valid_f = valid.unsqueeze(1).float()
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2).float() * valid_f
        probs = probs * valid_f
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        cardinality = probs.sum(dims) + one_hot.sum(dims)
        dice_per_class = (2 * intersection + self.dice_smooth) / (cardinality + self.dice_smooth)
        present = one_hot.sum(dims) > 0
        dice_loss = 1 - dice_per_class[present].mean()

        total = self.ce_weight * ce + self.dice_weight * dice_loss
        return total, {"ce": ce.detach(), "dice": dice_loss.detach()}
