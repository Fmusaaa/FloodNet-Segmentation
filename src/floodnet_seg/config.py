"""Pemuat konfigurasi proyek FloodNet.

Aturan keras #1: semua angka proyek hanya dari folder ``configs/``. Modul ini
membaca berkas YAML lalu mengubahnya menjadi *dataclass* bertipe, sehingga:

- kunci yang hilang, salah ketik, atau bertipe salah langsung ditolak dengan
  pesan jelas (bukan error aneh di tengah training);
- kode lain cukup menulis ``cfg.base.train.batch_size`` tanpa menebak kunci;
- isi konfigurasi bisa di-*hash* untuk dicatat di setiap run (PRD §7.3, §10).

Berkas yang dimuat:
    configs/base.yaml          data, latih, augmentasi, evaluasi, statistik
    configs/classes.yaml       ID kelas -> nama, kelompok, warna
    configs/models/<nama>.yaml satu berkas per model (M1, M2, M3)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"


class ConfigError(ValueError):
    """Konfigurasi tidak valid (kunci hilang/asing, tipe salah, atau tidak konsisten)."""


# ---------------------------------------------------------------------------
# Struktur configs/base.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathsConfig:
    raw_root: Path
    color_masks_root: Path
    color_palette_xlsx: Path
    cache_root: Path
    results_root: Path
    data_report_dir: Path
    splits_dir: Path
    smoke_results_root: Path
    failure_notes: Path         # dugaan penyebab kasus gagal (T5), ditulis penulis
    literature: Path            # angka FloodNet dari paper lain (T7)


@dataclass(frozen=True)
class DatasetConfig:
    splits: tuple[str, ...]
    image_dir: str
    mask_dir: str
    image_suffix: str
    mask_suffix: str
    color_mask_dirs: dict[str, str]
    expected_counts: dict[str, int]
    ignore_index: int

    def image_dir_for(self, split: str) -> str:
        return self.image_dir.format(split=split)

    def mask_dir_for(self, split: str) -> str:
        return self.mask_dir.format(split=split)


@dataclass(frozen=True)
class PreprocessConfig:
    cache_width: int
    cache_height: int
    image_interpolation: str
    mask_interpolation: str
    normalize_mean: tuple[float, float, float]
    normalize_std: tuple[float, float, float]
    cache_image_ext: str
    cache_png_compression: int
    cache_num_workers: int


@dataclass(frozen=True)
class CheckConfig:
    num_workers: int
    phash_hash_size: int
    phash_reduce_factor: int
    near_duplicate_max_hamming: int
    min_color_vote_share: float
    alignment_probe_width: int
    alignment_margin: float
    overlay_samples_per_split: int
    overlay_exif_samples: int
    overlay_seed: int
    overlay_width: int
    overlay_alpha: float


@dataclass(frozen=True)
class ExperimentConfig:
    models: tuple[str, ...]
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    lr: float
    weight_decay: float


@dataclass(frozen=True)
class SchedulerConfig:
    name: str
    warmup_epochs: int


@dataclass(frozen=True)
class EarlyStoppingConfig:
    monitor: str
    patience: int


@dataclass(frozen=True)
class LossConfig:
    ce_weight: float
    dice_weight: float
    ce_class_weights: bool
    dice_smooth: float


@dataclass(frozen=True)
class TrainConfig:
    crop_size: int
    batch_size: int
    max_epochs: int
    amp: bool
    cudnn_benchmark: bool
    keep_last_checkpoint: bool
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    early_stopping: EarlyStoppingConfig
    loss: LossConfig


@dataclass(frozen=True)
class AugmentConfig:
    scale_min: float
    scale_max: float
    scale_interpolation: str
    hflip_p: float
    vflip_p: float
    rot90_p: float
    brightness: float
    contrast: float
    saturation: float
    hue_degrees: float
    gaussian_blur_p: float
    gaussian_blur_sigma: tuple[float, float]


@dataclass(frozen=True)
class LoaderConfig:
    train_workers: int
    eval_workers: int
    prefetch_per_worker: int
    timeout_seconds: float


@dataclass(frozen=True)
class EvaluateConfig:
    batch_size: int


@dataclass(frozen=True)
class StatsConfig:
    bootstrap_resamples: int
    bootstrap_seed: int
    alpha: float
    correction: str
    comparisons: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class EfficiencyConfig:
    warmup_iters: int
    timed_iters: int
    batch_size: int


@dataclass(frozen=True)
class ReportConfig:
    n_failure_cases: int
    n_examples: int
    example_seed: int
    n_confused_pairs: int
    figure_dpi: int


@dataclass(frozen=True)
class SmokeConfig:
    """Ukuran kecil untuk `floodnet all --smoke` (data sintetis, beberapa detik-menit)."""

    counts: dict[str, int]
    raw_width: int
    raw_height: int
    color_mask_size: int
    noise_std: float
    jpeg_quality: int
    data_seed: int
    cache_width: int
    cache_height: int
    crop_size: int
    batch_size: int
    max_epochs: int
    warmup_epochs: int
    patience: int
    num_workers: int
    seeds: tuple[int, ...]
    pretrained: bool


@dataclass(frozen=True)
class BaseConfig:
    paths: PathsConfig
    dataset: DatasetConfig
    preprocess: PreprocessConfig
    check: CheckConfig
    experiment: ExperimentConfig
    train: TrainConfig
    augment: AugmentConfig
    loader: LoaderConfig
    evaluate: EvaluateConfig
    stats: StatsConfig
    efficiency: EfficiencyConfig
    report: ReportConfig
    smoke: SmokeConfig


# ---------------------------------------------------------------------------
# Struktur configs/classes.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassInfo:
    readme_order: int
    name: str
    groups: tuple[str, ...]
    id: int | None
    color: tuple[int, int, int] | None


@dataclass(frozen=True)
class ClassesConfig:
    verified: bool
    verification_note: str | None   # dasar verifikasi (diisi saat verified = true)
    num_classes: int
    classes: tuple[ClassInfo, ...]

    def require_verified(self) -> None:
        """Hentikan proses bila ID kelas belum diverifikasi dari data (aturan keras #3)."""
        if not self.verified:
            raise ConfigError(
                "ID kelas belum diverifikasi dari data (configs/classes.yaml: verified = false). "
                "Jalankan `floodnet check` (Fase 2) terlebih dulu."
            )

    @property
    def names(self) -> tuple[str, ...]:
        """Nama kelas, urut sesuai ID (bila terverifikasi) atau urutan README."""
        return tuple(c.name for c in self.ordered())

    def ordered(self) -> tuple[ClassInfo, ...]:
        """Kelas diurutkan menurut ID; sebelum verifikasi, menurut urutan README."""
        if self.verified:
            return tuple(sorted(self.classes, key=lambda c: typing.cast(int, c.id)))
        return tuple(sorted(self.classes, key=lambda c: c.readme_order))

    def ids_in_group(self, group: str) -> tuple[int, ...]:
        """ID kelas yang termasuk satu kelompok analisis, mis. ``flooded``."""
        self.require_verified()
        return tuple(typing.cast(int, c.id) for c in self.ordered() if group in c.groups)


# ---------------------------------------------------------------------------
# Struktur configs/models/<nama>.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    id: str
    name: str
    display_name: str
    role: str
    architecture: str
    encoder_name: str
    encoder_weights: str | None
    arch_params: dict[str, Any]


# ---------------------------------------------------------------------------
# Gabungan seluruh konfigurasi
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectConfig:
    """Seluruh konfigurasi proyek yang sudah divalidasi."""

    root: Path
    config_dir: Path
    base: BaseConfig
    classes: ClassesConfig
    models: dict[str, ModelConfig]
    config_hash: str

    def model(self, name: str) -> ModelConfig:
        """Ambil konfigurasi satu model menurut nama berkasnya, mis. ``m1_unet_r34``."""
        if name not in self.models:
            raise ConfigError(f"Model '{name}' tidak dikenal. Pilihan: {', '.join(sorted(self.models))}")
        return self.models[name]


# ---------------------------------------------------------------------------
# Pembangun dataclass generik dari dict YAML
# ---------------------------------------------------------------------------


def _type_error(where: str, expected: str, value: Any) -> ConfigError:
    return ConfigError(f"{where}: harus {expected}, tetapi berisi {value!r} ({type(value).__name__})")


def _build(tp: Any, value: Any, where: str) -> Any:
    """Ubah nilai YAML ``value`` menjadi tipe ``tp`` sambil memeriksa kecocokannya.

    ``where`` adalah lokasi kunci (mis. ``base.yaml:train.batch_size``) untuk
    pesan error yang mudah dilacak.
    """
    origin = typing.get_origin(tp)

    # Dataclass: setiap field wajib ada; kunci asing ditolak (menangkap salah ketik).
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise _type_error(where, "berupa mapping (kunci: nilai)", value)
        hints = typing.get_type_hints(tp)
        field_names = [f.name for f in dataclasses.fields(tp)]
        unknown = sorted(set(value) - set(field_names))
        missing = [n for n in field_names if n not in value]
        if unknown:
            raise ConfigError(f"{where}: kunci tidak dikenal {unknown}")
        if missing:
            raise ConfigError(f"{where}: kunci wajib hilang {missing}")
        return tp(**{n: _build(hints[n], value[n], f"{where}.{n}") for n in field_names})

    # Opsional (X | None): null diterima, selain itu harus bertipe X.
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1:
            raise ConfigError(f"{where}: tipe gabungan {tp} belum didukung pemuat")
        return _build(non_none[0], value, where)

    # Tuple: panjang bebas (tuple[X, ...]) atau panjang tetap (tuple[X, Y, Z]).
    if origin is tuple:
        if not isinstance(value, list):
            raise _type_error(where, "berupa daftar", value)
        args = typing.get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_build(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
        if len(args) != len(value):
            raise ConfigError(f"{where}: harus berisi {len(args)} nilai, tetapi berisi {len(value)}")
        return tuple(_build(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value)))

    if origin is dict:
        if not isinstance(value, dict):
            raise _type_error(where, "berupa mapping (kunci: nilai)", value)
        key_tp, val_tp = typing.get_args(tp)
        return {_build(key_tp, k, f"{where}.<kunci>"): _build(val_tp, v, f"{where}.{k}") for k, v in value.items()}

    if tp is Any:
        return value
    if tp is Path:
        if not isinstance(value, str):
            raise _type_error(where, "berupa path (teks)", value)
        return Path(value)
    # bool dicek sebelum int karena di Python bool adalah turunan int.
    if tp is bool:
        if not isinstance(value, bool):
            raise _type_error(where, "true/false", value)
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _type_error(where, "bilangan bulat", value)
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _type_error(where, "bilangan (mis. 3.0e-4)", value)
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise _type_error(where, "teks", value)
        return value
    raise ConfigError(f"{where}: tipe {tp} belum didukung pemuat")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Berkas konfigurasi tidak ditemukan: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: isi teratas harus berupa mapping")
    return data


def _hash_raw(raw: dict[str, Any]) -> str:
    """SHA-256 dari isi konfigurasi (bukan teks berkas), jadi komentar tidak mengubah hash."""
    canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Validasi antar-kunci (hal yang tidak bisa dicek oleh tipe saja)
# ---------------------------------------------------------------------------


def _validate_classes(classes: ClassesConfig, ignore_index: int) -> None:
    if len(classes.classes) != classes.num_classes:
        raise ConfigError(
            f"classes.yaml: num_classes = {classes.num_classes}, tetapi ada {len(classes.classes)} kelas"
        )
    orders = sorted(c.readme_order for c in classes.classes)
    if orders != list(range(1, classes.num_classes + 1)):
        raise ConfigError(f"classes.yaml: readme_order harus 1..{classes.num_classes} tanpa duplikat")
    names = [c.name for c in classes.classes]
    if len(set(names)) != len(names):
        raise ConfigError("classes.yaml: nama kelas tidak boleh duplikat")
    if not classes.verified:
        return
    # Setelah verifikasi (Fase 2): ID & warna wajib lengkap dan konsisten.
    if not (classes.verification_note or "").strip():
        raise ConfigError("classes.yaml: verified = true wajib disertai verification_note (dasar verifikasi)")
    ids = [c.id for c in classes.classes]
    if any(i is None for i in ids):
        raise ConfigError("classes.yaml: verified = true, tetapi ada kelas tanpa id")
    if len(set(ids)) != len(ids):
        raise ConfigError(f"classes.yaml: id kelas duplikat {ids}")
    if ignore_index in ids:
        raise ConfigError(f"classes.yaml: id kelas bentrok dengan ignore_index ({ignore_index})")
    if sorted(ids) != list(range(classes.num_classes)):  # type: ignore[type-var]
        # Kanal keluaran model ke-k = kelas ber-ID k, jadi ID harus 0..N-1 tanpa celah.
        raise ConfigError(f"classes.yaml: id kelas harus 0..{classes.num_classes - 1} tanpa celah, tetapi {sorted(ids)}")  # type: ignore[type-var]
    for c in classes.classes:
        if c.color is None:
            raise ConfigError(f"classes.yaml: kelas '{c.name}' belum punya warna")
        if any(not 0 <= v <= 255 for v in c.color):
            raise ConfigError(f"classes.yaml: warna kelas '{c.name}' harus RGB 0-255")


def _validate_base(base: BaseConfig, models: dict[str, ModelConfig]) -> None:
    ds = base.dataset
    if set(ds.expected_counts) != set(ds.splits):
        raise ConfigError("base.yaml: dataset.expected_counts harus punya kunci yang sama dengan dataset.splits")
    if set(ds.color_mask_dirs) != set(ds.splits):
        raise ConfigError("base.yaml: dataset.color_mask_dirs harus punya kunci yang sama dengan dataset.splits")
    if "{split}" not in ds.image_dir or "{split}" not in ds.mask_dir:
        raise ConfigError("base.yaml: dataset.image_dir dan mask_dir harus memuat '{split}'")
    if not 0 < base.check.min_color_vote_share <= 1:
        raise ConfigError("base.yaml: check.min_color_vote_share harus di antara 0 dan 1")
    if not 0 <= base.check.alignment_margin < 1:
        raise ConfigError("base.yaml: check.alignment_margin harus di antara 0 dan 1")
    if not 0 <= base.check.overlay_alpha <= 1:
        raise ConfigError("base.yaml: check.overlay_alpha harus di antara 0 dan 1")
    for name in base.experiment.models:
        if name not in models:
            raise ConfigError(f"base.yaml: experiment.models menyebut '{name}', tetapi configs/models/{name}.yaml tidak ada")
    for a, b in base.stats.comparisons:
        for name in (a, b):
            if name not in base.experiment.models:
                raise ConfigError(f"base.yaml: stats.comparisons menyebut '{name}' yang tidak ada di experiment.models")
    st = base.stats
    if st.correction != "holm":
        raise ConfigError("base.yaml: stats.correction hanya mendukung 'holm' (PRD §9.2)")
    if not 0 < st.alpha < 1 or st.bootstrap_resamples < 1:
        raise ConfigError("base.yaml: stats.alpha harus di antara 0 dan 1, stats.bootstrap_resamples >= 1")
    ef = base.efficiency
    if ef.warmup_iters < 0 or ef.timed_iters < 1 or ef.batch_size < 1:
        raise ConfigError("base.yaml: efficiency.warmup_iters >= 0, timed_iters >= 1, batch_size >= 1")
    rp = base.report
    if min(rp.n_failure_cases, rp.n_examples, rp.n_confused_pairs, rp.figure_dpi) < 1:
        raise ConfigError("base.yaml: report.n_failure_cases, n_examples, n_confused_pairs, figure_dpi harus >= 1")
    if rp.example_seed not in base.experiment.seeds or rp.example_seed not in base.smoke.seeds:
        raise ConfigError("base.yaml: report.example_seed harus ada di experiment.seeds dan smoke.seeds")
    if len(set(base.experiment.seeds)) != len(base.experiment.seeds):
        raise ConfigError("base.yaml: experiment.seeds tidak boleh duplikat")
    pp = base.preprocess
    if base.train.crop_size > min(pp.cache_width, pp.cache_height):
        raise ConfigError("base.yaml: train.crop_size tidak boleh lebih besar dari ukuran cache")
    aug = base.augment
    if not 0 < aug.scale_min <= aug.scale_max:
        raise ConfigError("base.yaml: augment harus 0 < scale_min <= scale_max")
    for key in ("hflip_p", "vflip_p", "rot90_p", "gaussian_blur_p"):
        if not 0 <= getattr(aug, key) <= 1:
            raise ConfigError(f"base.yaml: augment.{key} adalah peluang, harus di antara 0 dan 1")
    if not 0 < aug.gaussian_blur_sigma[0] <= aug.gaussian_blur_sigma[1]:
        raise ConfigError("base.yaml: augment.gaussian_blur_sigma harus [min, maks] dengan 0 < min <= maks")
    tr = base.train
    if tr.batch_size < 2:
        raise ConfigError("base.yaml: train.batch_size minimal 2 (BatchNorm pada cabang pooling ASPP butuh > 1 sampel)")
    if tr.scheduler.warmup_epochs >= tr.max_epochs:
        raise ConfigError("base.yaml: train.scheduler.warmup_epochs harus lebih kecil dari max_epochs")
    if tr.loss.ce_class_weights:
        raise ConfigError("base.yaml: train.loss.ce_class_weights = true belum didukung (keputusan K5: tanpa bobot kelas)")
    if tr.early_stopping.monitor != "val_miou":
        raise ConfigError("base.yaml: train.early_stopping.monitor hanya mendukung 'val_miou' (PRD §7.1)")
    if tr.optimizer.name != "adamw" or tr.scheduler.name != "cosine":
        raise ConfigError("base.yaml: hanya optimizer 'adamw' dan scheduler 'cosine' yang didukung (PRD §7.1)")
    ld = base.loader
    if ld.train_workers < 0 or ld.eval_workers < 0 or ld.prefetch_per_worker < 1 or ld.timeout_seconds <= 0:
        raise ConfigError("base.yaml: loader.*_workers >= 0, prefetch_per_worker >= 1, timeout_seconds > 0")
    sm = base.smoke
    if set(sm.counts) != set(ds.splits):
        raise ConfigError("base.yaml: smoke.counts harus punya kunci yang sama dengan dataset.splits")
    if sm.crop_size > min(sm.cache_width, sm.cache_height) or sm.batch_size < 2:
        raise ConfigError("base.yaml: smoke.crop_size <= ukuran cache smoke dan smoke.batch_size >= 2")
    if sm.warmup_epochs >= sm.max_epochs:
        raise ConfigError("base.yaml: smoke.warmup_epochs harus lebih kecil dari smoke.max_epochs")


# ---------------------------------------------------------------------------
# Fungsi publik
# ---------------------------------------------------------------------------


def load_config(config_dir: Path | None = None, root: Path | None = None) -> ProjectConfig:
    """Muat, validasi, dan gabungkan seluruh konfigurasi proyek.

    Args:
        config_dir: folder konfigurasi; bawaan ``<akar proyek>/configs``.
        root: akar proyek untuk path relatif; bawaan folder induk ``config_dir``.

    Returns:
        ``ProjectConfig`` yang sudah divalidasi; path di ``base.paths`` sudah absolut.

    Raises:
        ConfigError: bila ada berkas hilang, kunci hilang/asing, tipe salah,
            atau isian yang saling bertentangan.
    """
    config_dir = (config_dir or DEFAULT_CONFIG_DIR).resolve()
    root = (root or config_dir.parent).resolve()

    raw_base = _read_yaml(config_dir / "base.yaml")
    raw_classes = _read_yaml(config_dir / "classes.yaml")
    model_files = sorted((config_dir / "models").glob("*.yaml"))
    if not model_files:
        raise ConfigError(f"Tidak ada konfigurasi model di {config_dir / 'models'}")
    raw_models = {p.stem: _read_yaml(p) for p in model_files}

    base: BaseConfig = _build(BaseConfig, raw_base, "base.yaml")
    classes: ClassesConfig = _build(ClassesConfig, raw_classes, "classes.yaml")
    models: dict[str, ModelConfig] = {}
    for stem, raw in raw_models.items():
        model = _build(ModelConfig, raw, f"models/{stem}.yaml")
        if model.name != stem:
            raise ConfigError(f"models/{stem}.yaml: name = '{model.name}' harus sama dengan nama berkas '{stem}'")
        models[stem] = model

    _validate_classes(classes, base.dataset.ignore_index)
    _validate_base(base, models)

    # Path relatif di base.yaml dianggap relatif terhadap akar proyek.
    resolved = {f.name: (root / getattr(base.paths, f.name)).resolve() for f in dataclasses.fields(PathsConfig)}
    base = dataclasses.replace(base, paths=PathsConfig(**resolved))

    config_hash = _hash_raw({"base": raw_base, "classes": raw_classes, "models": raw_models})
    return ProjectConfig(
        root=root,
        config_dir=config_dir,
        base=base,
        classes=classes,
        models=models,
        config_hash=config_hash,
    )
