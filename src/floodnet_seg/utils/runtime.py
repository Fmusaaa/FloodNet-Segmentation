"""Hal-hal "lingkungan jalan": pilih perangkat, atur seed, catat info sistem (PRD §7.3, §10)."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch


# Konstanta API Windows SetThreadExecutionState (bukan angka eksperimen).
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def keep_system_awake() -> Iterator[None]:
    """Selama blok ini berjalan, minta Windows tidak tidur (sleep) karena komputer dianggap menganggur.

    Ini hanya permintaan sementara milik proses ini, seperti yang dilakukan pemutar video: tidak mengubah
    pengaturan daya, dan otomatis hilang saat proses selesai atau dimatikan. Layar tetap boleh mati.
    Menutup lid atau memilih Sleep secara manual tetap membuat laptop tidur. Di macOS/Linux tidak melakukan apa-apa.
    """
    if sys.platform != "win32":
        yield
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def select_device() -> torch.device:
    """Pilih perangkat tercepat yang tersedia: GPU NVIDIA (cuda) -> Apple (mps) -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Samakan titik awal semua pembangkit acak (Python, NumPy, PyTorch CPU & GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # juga mengatur seed semua GPU CUDA


def rng_state() -> dict[str, Any]:
    """Simpan keadaan pembangkit acak (untuk checkpoint, agar lanjutan run tetap konsisten)."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def git_commit(root: Path) -> dict[str, Any]:
    """Commit git kode yang sedang dipakai + apakah ada perubahan yang belum di-commit."""
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def system_info(device: torch.device) -> dict[str, Any]:
    """Versi perangkat lunak & perangkat keras untuk `run_info.json` (PRD §7.3)."""
    import cv2
    import segmentation_models_pytorch as smp

    info: dict[str, Any] = {
        "device": device.type,
        "os": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "segmentation_models_pytorch": smp.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / 1024**3, 2)
    return info
