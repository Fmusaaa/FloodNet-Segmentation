"""Tes `floodnet check` (PRD §5.3, §11.1 test_integrity) pada data sintetis."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image

from floodnet_seg.cli import main
from floodnet_seg.config import load_config
from floodnet_seg.data.cache import cache_paths, run_cache
from floodnet_seg.data.check import (
    EVIDENCE_CONTRADICTS,
    EVIDENCE_STRONG,
    EVIDENCE_WEAK,
    build_mapping,
    run_check,
)
from floodnet_seg.data.integrity import STATUS_OK, ColorEvidence
from floodnet_seg.data.palette import normalize_class_name, read_palette_xlsx
from floodnet_seg.data.splits import read_split_list, split_list_hash
from floodnet_seg.utils.synthetic import colorize, make_synthetic_floodnet, write_palette_xlsx
from tests.conftest import (
    TEST_COLORS,
    TEST_NAMES,
    read_yaml,
    synthetic_spec,
    unverify_classes,
    verify_classes,
    write_yaml,
)


def _paths(config_dir: Path, split: str, stem: str) -> tuple[Path, Path]:
    base = load_config(config_dir).base
    raw = base.paths.raw_root
    ds = base.dataset
    return (raw / ds.image_dir_for(split) / f"{stem}{ds.image_suffix}",
            raw / ds.mask_dir_for(split) / f"{stem}{ds.mask_suffix}")


def test_palette_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "palette.xlsx"
    write_palette_xlsx(path, [("road-non-flooded", (140, 140, 140)), ("water", (61, 230, 250))])
    palette = read_palette_xlsx(path)
    assert palette == {"road non flooded": (140, 140, 140), "water": (61, 230, 250)}
    assert normalize_class_name("Road Non-Flooded") == "road non flooded"


def test_clean_data_unverified(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, stems = synthetic_project
    unverify_classes(config_dir)
    cfg = load_config(config_dir)
    result = run_check(cfg, num_workers=1, progress=False)

    assert all(r.status == STATUS_OK for r in result.records)
    assert {s: c[2] for s, c in result.counts.items()} == {"train": 4, "val": 2, "test": 2}
    assert sorted(result.observed_values) == list(range(10))
    assert result.foreign_values == ()          # belum ada ID terverifikasi untuk dibandingkan
    assert result.mapping_consistent            # ID -> warna -> nama lengkap
    assert all(m.status == EVIDENCE_STRONG for m in result.mapping)
    assert [m.class_name for m in result.mapping] == [c.name for c in cfg.classes.ordered()]
    assert not result.verified and not result.needs_author
    assert result.overlay_paths == []           # overlay hanya setelah verifikasi

    entries = read_split_list(cfg.base.paths.splits_dir, "train")
    assert [e.stem for e in entries] == stems["train"]
    assert len(entries[0].image_sha256) == 64
    assert "Langkah berikutnya" in result.summary_path.read_text(encoding="utf-8")
    for name in ("integrity.csv", "class_stats.csv", "color_mapping.csv", "duplicates.csv"):
        assert (cfg.base.paths.data_report_dir / name).is_file()


def test_split_list_hash_is_stable(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, _ = synthetic_project
    cfg = load_config(config_dir)
    run_check(cfg, num_workers=1, progress=False)
    first = split_list_hash(cfg.base.paths.splits_dir, "val")
    run_check(cfg, num_workers=1, progress=False)
    assert split_list_hash(cfg.base.paths.splits_dir, "val") == first


def test_faults_detected(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, stems = synthetic_project
    # 1) foto tanpa mask
    _, missing_mask = _paths(config_dir, "train", stems["train"][0])
    missing_mask.unlink()
    # 2) mask beda ukuran
    _, val_mask = _paths(config_dir, "val", stems["val"][0])
    cv2.imwrite(str(val_mask), np.zeros((40, 60), dtype=np.uint8))
    # 3) mask tanpa foto
    _, some_mask = _paths(config_dir, "train", stems["train"][1])
    shutil.copy(some_mask, some_mask.with_name("99999_lab.png"))
    # 4) foto rusak
    broken_image, _ = _paths(config_dir, "test", stems["test"][0])
    broken_image.write_bytes(b"bukan jpeg")
    # 5) foto train disalin ke test (kebocoran data)
    src_image, src_mask = _paths(config_dir, "train", stems["train"][2])
    dup_image, dup_mask = _paths(config_dir, "test", "88888")
    shutil.copy(src_image, dup_image)
    shutil.copy(src_mask, dup_mask)

    result = run_check(load_config(config_dir), num_workers=1, progress=False)
    by_key = {(r.split, r.stem): r for r in result.records}
    assert "foto tanpa mask" in by_key[("train", stems["train"][0])].reasons
    assert any("ukuran foto 64x48 != mask 60x40" in s for s in by_key[("val", stems["val"][0])].reasons)
    assert "mask tanpa foto" in by_key[("train", "99999")].reasons
    assert any("foto tidak terbaca" in s for s in by_key[("test", stems["test"][0])].reasons)
    assert any(d.stem_a == stems["train"][2] and d.stem_b == "88888" and d.hamming == 0 and d.same_file
               for d in result.duplicates)
    # Yang dikeluarkan tidak masuk daftar split.
    cfg = load_config(config_dir)
    assert stems["train"][0] not in [e.stem for e in read_split_list(cfg.base.paths.splits_dir, "train")]
    assert result.counts["train"] == (4, 4, 3, 1445)  # 4 foto, 4 mask (1 yatim), 3 valid


def test_verified_clean_data_writes_overlays(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    config_dir, _ = synthetic_project
    verify_classes(config_dir)
    cfg = load_config(config_dir)
    result = run_check(cfg, num_workers=1, progress=False)
    assert result.verified and result.mapping_consistent and not result.needs_author
    per_split = cfg.base.check.overlay_samples_per_split
    # Data sintetis tanpa tag EXIF -> hanya contoh acak per split.
    assert len(result.overlay_paths) == min(per_split, 4) + min(per_split, 2) + min(per_split, 2)
    assert all(p.is_file() for p in result.overlay_paths)
    with (cfg.base.paths.data_report_dir / "class_stats.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["class_name"] for r in rows} == {c.name for c in cfg.classes.classes}
    assert main(["--config-dir", str(config_dir), "check", "--workers", "1"]) == 0


def test_foreign_value_stops(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    """Aturan keras #3: nilai asing di mask -> berhenti dan tanya penulis."""
    config_dir, stems = synthetic_project
    verify_classes(config_dir)
    _, mask_path = _paths(config_dir, "train", stems["train"][0])
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    mask[:2, :2] = 77
    cv2.imwrite(str(mask_path), mask)

    result = run_check(load_config(config_dir), num_workers=1, progress=False)
    assert result.foreign_values == (77,)
    assert result.needs_author
    assert result.overlay_paths == []
    assert "NILAI ASING" in result.summary_path.read_text(encoding="utf-8")
    assert main(["--config-dir", str(config_dir), "check", "--workers", "1"]) == 1


def test_wrong_class_ids_detected(synthetic_project: tuple[Path, dict[str, list[str]]]) -> None:
    """classes.yaml yang menukar ID Water dan Tree harus ketahuan dari bukti warna."""
    config_dir, _ = synthetic_project
    verify_classes(config_dir, ids=[0, 1, 2, 3, 4, 6, 5, 7, 8, 9])
    result = run_check(load_config(config_dir), num_workers=1, progress=False)
    assert not result.mapping_consistent
    assert result.needs_author
    contradicted = {m.class_id for m in result.mapping if m.status == EVIDENCE_CONTRADICTS}
    assert contradicted == {5, 6}


def _evidence(class_id: int, rgb: tuple[int, int, int], share: float) -> ColorEvidence:
    return ColorEvidence(class_id=class_id, dominant_rgb=rgb, vote_share=share, pixel_agreement=share,
                         n_images=10, n_pixels=100, votes=((rgb, int(10 * share)),))


def test_weak_id_resolved_by_elimination(config_copy: Path) -> None:
    """Satu ID berbukti lemah + satu kelas tersisa -> diusulkan lewat eliminasi (seperti ID 0 FloodNet)."""
    unverify_classes(config_copy)
    cfg = load_config(config_copy)
    palette = {normalize_class_name(n): c for n, c in zip(TEST_NAMES, TEST_COLORS)}
    observed = {i: 100 for i in range(10)}
    evidence = {i: _evidence(i, TEST_COLORS[i], 0.9) for i in range(1, 10)}
    evidence[0] = _evidence(0, (0, 163, 255), 0.47)   # warna non-palet, bukan mayoritas
    rows, problems = build_mapping(observed, evidence, palette, cfg.classes, 0.5)
    assert problems == []
    assert rows[0].status == EVIDENCE_WEAK and rows[0].class_name == "Background"
    assert any("eliminasi" in n for n in rows[0].notes)
    assert all(r.status == EVIDENCE_STRONG for r in rows[1:])


def test_exif_rotated_photo_is_aligned_after_rotation(config_copy: Path) -> None:
    """Foto tersimpan terbalik + tag EXIF 3: pemeriksa & cache harus memakai foto yang sudah diputar."""
    _shrink = read_yaml(config_copy / "base.yaml")
    _shrink["preprocess"].update(cache_width=32, cache_height=24)
    _shrink["train"]["crop_size"] = 16
    write_yaml(config_copy / "base.yaml", _shrink)
    cfg = load_config(config_copy)
    stems = make_synthetic_floodnet(cfg.base, synthetic_spec({"train": 3, "val": 1, "test": 1}))
    image_path, mask_path = _paths(config_copy, "train", stems["train"][0])
    upright = np.asarray(Image.open(image_path).convert("RGB"))
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 3
    Image.fromarray(np.rot90(upright, 2).copy()).save(image_path, quality=95, exif=exif)

    verify_classes(config_copy)
    cfg = load_config(config_copy)
    result = run_check(cfg, num_workers=1, progress=False)
    rec = next(r for r in result.records if r.stem == stems["train"][0])
    assert rec.exif_orientation == 3 and rec.status == STATUS_OK
    assert rec.align_rot180 is not None and rec.align_stored is not None
    assert rec.align_rot180 < rec.align_stored   # foto diputar lebih sejajar dengan mask
    assert any(p.name.startswith("exif_") for p in result.overlay_paths)

    run_cache(cfg, num_workers=1, progress=False)
    cached_image, cached_mask = cache_paths(cfg.base.paths.cache_root, "train", stems["train"][0],
                                            cfg.base.preprocess.cache_image_ext)
    image = cv2.cvtColor(cv2.imread(str(cached_image)), cv2.COLOR_BGR2RGB).astype(float)
    expected = colorize(cv2.imread(str(cached_mask), cv2.IMREAD_UNCHANGED), dict(enumerate(TEST_COLORS))).astype(float)
    error_cached = np.abs(image - expected).mean()
    error_if_not_rotated = np.abs(np.rot90(image, 2) - expected).mean()
    assert error_cached < error_if_not_rotated


def test_palette_colors_match_test_constants() -> None:
    """Penjaga: warna tes harus 10 warna berbeda agar rantai bukti bermakna."""
    assert len(set(TEST_COLORS)) == 10
