"""Pengaturan untuk proses paralel (pemuat data, `check`, `cache`).

Temuan F3 di Windows: tiap proses anak yang mengimpor NumPy memesan ±0,6 GB memori
virtual karena pustaka OpenBLAS menyiapkan penyangga untuk SETIAP thread CPU (20 thread
di i7-13650HX). Proses anak kita hanya membaca gambar dan mengolah array kecil, tidak
butuh aljabar linear paralel, jadi OpenBLAS cukup 1 thread: pemesanan turun ke ±0,03 GB.

Variabel lingkungan dibaca saat NumPy dimuat. Proses utama sudah memuat NumPy sebelum
fungsi ini dipanggil, jadi yang terpengaruh hanya proses anak yang dibuat sesudahnya.
"""

from __future__ import annotations

import os

_BLAS_THREADS_PER_CHILD = "1"


def limit_child_blas_threads() -> None:
    """Batasi OpenBLAS di proses anak menjadi 1 thread (kecuali pengguna sudah mengaturnya sendiri)."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", _BLAS_THREADS_PER_CHILD)
