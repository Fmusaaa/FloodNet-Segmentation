"""Pemuat batch paralel yang hemat memori di Windows (pengganti ``torch.utils.data.DataLoader``).

Proses anak hanya menjalankan kode NumPy/OpenCV dari ``dataset.py`` (tanpa PyTorch), jadi
tiap proses memakai ratusan MB, bukan ±1,5 GB memori virtual. Proses utama mengubah
array menjadi tensor.

Cara kerja:
- daftar kunci dari sampler dipotong menjadi batch;
- paling banyak ``workers x prefetch_per_worker`` batch dikerjakan lebih dulu (dibatasi
  agar RAM tidak penuh oleh batch yang menunggu);
- urutan batch yang keluar SELALU sama dengan urutan sampler, berapa pun jumlah proses;
- kumpulan proses (pool) dibuat sekali dan dipakai ulang tiap epoch; tutup dengan ``close()``;
- bila proses anak mati/macet lebih dari ``timeout_seconds``, muncul ``LoaderError``.
"""

from __future__ import annotations

import multiprocessing as mp
from collections import deque
from collections.abc import Iterable, Iterator
from itertools import islice
from multiprocessing.pool import AsyncResult, Pool
from typing import Any

import cv2
import numpy as np
import torch

from floodnet_seg.data.dataset import EpochSampler, FloodNetDataset, Item, Key
from floodnet_seg.utils.parallel import limit_child_blas_threads

Batch = tuple[torch.Tensor, torch.Tensor, list[int]]
_ArrayBatch = tuple[np.ndarray, np.ndarray, list[int]]

_WORKER_DATASET: FloodNetDataset | None = None   # diisi sekali di tiap proses anak


class LoaderError(RuntimeError):
    """Proses pemuat data gagal atau tidak merespons."""


def _init_worker(dataset: FloodNetDataset) -> None:
    global _WORKER_DATASET
    cv2.setNumThreads(1)  # paralelisme sudah antar-proses
    _WORKER_DATASET = dataset


def collate(items: Iterable[Item]) -> _ArrayBatch:
    items = list(items)
    return (np.stack([i[0] for i in items]), np.stack([i[1] for i in items]), [int(i[2]) for i in items])


def _load_batch(keys: list[Key]) -> _ArrayBatch:
    assert _WORKER_DATASET is not None
    return collate(_WORKER_DATASET[k] for k in keys)


class BatchLoader:
    """Batch tensor (foto, mask, indeks) dari ``FloodNetDataset``."""

    def __init__(self, dataset: FloodNetDataset, batch_size: int, *, sampler: EpochSampler | None = None,
                 drop_last: bool = False, workers: int = 0, prefetch_per_worker: int = 1,
                 timeout_seconds: float = 300.0, pin_memory: bool = False) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.sampler = sampler
        self.drop_last = drop_last
        self.workers = workers
        self.prefetch = max(1, workers * prefetch_per_worker)
        self.timeout_seconds = timeout_seconds
        self.pin_memory = pin_memory
        self._pool: Pool | None = None

    def set_epoch(self, epoch: int) -> None:
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        n = len(self.sampler) if self.sampler is not None else len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def _batches(self) -> list[list[Key]]:
        keys: list[Key] = list(self.sampler) if self.sampler is not None else list(range(len(self.dataset)))
        batches = [keys[i:i + self.batch_size] for i in range(0, len(keys), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        return batches

    def _to_torch(self, batch: _ArrayBatch) -> Batch:
        images, masks, indices = batch
        x, y = torch.from_numpy(images), torch.from_numpy(masks)
        if self.pin_memory:  # memori "terkunci" -> salin ke GPU lebih cepat & bisa asinkron
            x, y = x.pin_memory(), y.pin_memory()
        return x, y, indices

    def _get_pool(self) -> Pool:
        if self._pool is None:
            limit_child_blas_threads()
            # "spawn" di semua OS: aman bersama CUDA dan sama perilakunya di Windows/Mac/Linux.
            self._pool = mp.get_context("spawn").Pool(self.workers, initializer=_init_worker,
                                                       initargs=(self.dataset,))
        return self._pool

    def __iter__(self) -> Iterator[Batch]:
        batches = self._batches()
        if self.workers == 0:
            for keys in batches:
                yield self._to_torch(collate(self.dataset[k] for k in keys))
            return
        pool = self._get_pool()
        pending = iter(batches)
        window: deque[AsyncResult[Any]] = deque(
            pool.apply_async(_load_batch, (keys,)) for keys in islice(pending, self.prefetch))
        while window:
            try:
                batch = window.popleft().get(timeout=self.timeout_seconds)
            except mp.TimeoutError as exc:
                raise LoaderError(f"Proses pemuat data tidak merespons selama {self.timeout_seconds:.0f} detik "
                                  "(mungkin mati karena memori habis).") from exc
            following = next(pending, None)
            if following is not None:
                window.append(pool.apply_async(_load_batch, (following,)))
            yield self._to_torch(batch)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> BatchLoader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
