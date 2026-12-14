"""Tes model (PRD §11.1 `test_models`): M1-M3 menghasilkan 10 x H x W untuk 512x512 dan 1024x768."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from floodnet_seg.config import ConfigError, load_config
from floodnet_seg.models.factory import build_model, count_parameters
from floodnet_seg.models.losses import CeDiceLoss

CFG = load_config()


@pytest.mark.parametrize("name", CFG.base.experiment.models)
def test_output_shapes(name: str) -> None:
    model = build_model(CFG.model(name), CFG.classes.num_classes, pretrained=False).eval()
    crop = CFG.base.train.crop_size
    full = (CFG.base.preprocess.cache_height, CFG.base.preprocess.cache_width)
    with torch.no_grad():
        assert model(torch.zeros(1, 3, crop, crop)).shape == (1, 10, crop, crop)
        assert model(torch.zeros(1, 3, *full)).shape == (1, 10, *full)


def test_m3_differs_from_m2_only_in_encoder() -> None:
    """Kontrol M3 sah hanya bila decoder-nya sama dengan M2 dan encoder-nya sama dengan M1."""
    m1, m2, m3 = (CFG.model(n) for n in CFG.base.experiment.models)
    assert m3.architecture == m2.architecture and m3.arch_params == m2.arch_params
    assert m3.encoder_name == m1.encoder_name
    sizes = [count_parameters(build_model(m, 10, pretrained=False)) for m in (m1, m2, m3)]
    assert sizes[2] < sizes[1]  # ResNet-34 lebih kecil dari ResNet-50


def test_unknown_architecture_rejected() -> None:
    bad = dataclasses.replace(CFG.model("m1_unet_r34"), architecture="TidakAda")
    with pytest.raises(ConfigError, match="TidakAda"):
        build_model(bad, 10, pretrained=False)


def test_model_and_loss_can_overfit_one_batch() -> None:
    """Uji kewarasan: model + loss + optimizer mampu "menghafal" satu batch kecil.

    Bila loss tidak turun di sini, ada yang salah di sambungan model-loss-optimizer.
    """
    torch.manual_seed(0)
    model = build_model(CFG.model("m1_unet_r34"), 3, pretrained=False)
    images = torch.randn(2, 3, 64, 64)
    target = torch.zeros(2, 64, 64, dtype=torch.long)
    target[:, :32] = 1
    target[:, :, 40:] = 2
    criterion = CeDiceLoss(3, 255, 1.0, 1.0, 1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    losses = []
    for _ in range(40):
        loss, _ = criterion(model(images), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]
