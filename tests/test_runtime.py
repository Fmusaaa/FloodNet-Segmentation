"""Uji utilitas lingkungan jalan (utils/runtime.py)."""

from __future__ import annotations

import sys

import pytest

from floodnet_seg.utils import runtime
from floodnet_seg.utils.runtime import keep_system_awake


def test_keep_system_awake_runs_body() -> None:
    ran = []
    with keep_system_awake():
        ran.append(True)
    assert ran == [True]


@pytest.mark.skipif(sys.platform != "win32", reason="SetThreadExecutionState hanya ada di Windows")
def test_keep_system_awake_requests_and_releases() -> None:
    import ctypes

    kernel32 = ctypes.windll.kernel32
    awake = runtime._ES_CONTINUOUS | runtime._ES_SYSTEM_REQUIRED
    with keep_system_awake():
        # Nilai kembalian = status sebelumnya: di dalam blok, permintaan "jangan tidur" sedang aktif.
        assert kernel32.SetThreadExecutionState(awake) & 0xFFFFFFFF == awake
    # Setelah blok, permintaan dilepas lagi (hanya ES_CONTINUOUS tersisa).
    assert kernel32.SetThreadExecutionState(runtime._ES_CONTINUOUS) & 0xFFFFFFFF == runtime._ES_CONTINUOUS
