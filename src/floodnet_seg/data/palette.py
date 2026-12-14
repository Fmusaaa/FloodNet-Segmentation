"""Membaca palet warna resmi FloodNet (``ColorPalette-Values.xlsx``).

Berkas palet resmi berisi pasangan *nama kelas -> warna RGB*, misalnya
``building-flooded  (255, 0, 0)``. Palet ini dipakai sebagai mata rantai
terakhir verifikasi ID kelas di Fase 2: ID (dari mask label) -> warna (dari mask
berwarna) -> nama (dari palet).
"""

from __future__ import annotations

import re
from pathlib import Path

from openpyxl import load_workbook

RGB = tuple[int, int, int]

# Sel berisi teks seperti "(61, 230, 250)".
_RGB_CELL = re.compile(r"^\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)$")


def normalize_class_name(name: str) -> str:
    """Samakan penulisan nama kelas: 'Road Non-Flooded' dan 'road-non-flooded' -> 'road non flooded'."""
    return " ".join(re.split(r"[\s_\-]+", name.strip().lower())).strip()


def read_palette_xlsx(path: Path) -> dict[str, RGB]:
    """Baca palet resmi menjadi ``{nama ternormalisasi: (R, G, B)}``.

    Setiap sel berpola ``(R, G, B)`` dipasangkan dengan sel berisi teks tepat di
    kirinya (nama kelas). Posisi kolom tidak diasumsikan.

    Raises:
        FileNotFoundError: berkas tidak ada.
        ValueError: nama kelas yang sama punya dua warna berbeda, atau nilai > 255.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Berkas palet tidak ditemukan: {path}")
    workbook = load_workbook(path, read_only=True, data_only=True)
    palette: dict[str, RGB] = {}
    try:
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                for i, cell in enumerate(cells):
                    match = _RGB_CELL.match(cell)
                    if match is None or i == 0:
                        continue
                    rgb = tuple(int(g) for g in match.groups())
                    if any(v > 255 for v in rgb):
                        raise ValueError(f"Warna di luar 0-255 pada palet: {cell}")
                    name = normalize_class_name(cells[i - 1])
                    if name in palette and palette[name] != rgb:
                        raise ValueError(f"Kelas '{name}' punya dua warna di palet: {palette[name]} dan {rgb}")
                    palette[name] = rgb  # type: ignore[assignment]
    finally:
        workbook.close()
    return palette
