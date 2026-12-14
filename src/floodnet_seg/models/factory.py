"""Membangun model M1-M3 dari `configs/models/*.yaml` (PRD §6).

Semua model berasal dari pustaka ``segmentation_models_pytorch`` (smp). Isi berkas
YAML diteruskan apa adanya: ``architecture`` = nama kelas di smp (mis. ``Unet``),
``arch_params`` = argumen tambahan untuk kelas itu. Dengan begitu tidak ada angka
arsitektur yang tertulis di kode.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
from torch import nn

from floodnet_seg.config import ConfigError, ModelConfig


def build_model(model_cfg: ModelConfig, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Buat model segmentasi dengan ``num_classes`` kanal keluaran (logit, tanpa softmax).

    Args:
        model_cfg: isi ``configs/models/<nama>.yaml``.
        num_classes: banyaknya kelas (kanal keluaran).
        pretrained: ``True`` = pakai ``encoder_weights`` dari konfigurasi (mis. ImageNet,
            diunduh sekali lalu disimpan di cache); ``False`` = bobot acak (smoke test/pytest).
    """
    architecture = getattr(smp, model_cfg.architecture, None)
    if architecture is None:
        raise ConfigError(f"models/{model_cfg.name}.yaml: arsitektur '{model_cfg.architecture}' tidak ada di smp")
    return architecture(
        encoder_name=model_cfg.encoder_name,
        encoder_weights=model_cfg.encoder_weights if pretrained else None,
        classes=num_classes,
        activation=None,  # keluaran logit; softmax dihitung di loss / argmax saat prediksi
        **model_cfg.arch_params,
    )


def count_parameters(model: nn.Module) -> int:
    """Banyaknya parameter (bobot) model."""
    return sum(p.numel() for p in model.parameters())
