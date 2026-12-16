"""DDP-synced AnnotatedProteinDataModule (fixes Epoch-0 NCCL deadlock).

Root cause fixed (Meluxina jobs 5563712 & 5574066):
  In :mod:`byprot.datamodules.annotated_protein_datamodule`, setting
  ``shard_batches_across_ranks=True`` gives each DDP rank an independent random
  permutation before greedy ``max_tokens`` packing. Because different
  permutations pack into slightly different numbers of batches (e.g.
  ``[10779, 10766, 10775, 10791]`` on the 85.3K dataset), the shortest rank
  hits ``StopIteration`` first at the end of Epoch 0 and enters end-of-epoch
  ``ALLREDUCE(NumelIn=1)`` while the other ranks start another training step
  and enter DDP ``BROADCAST`` / gradient ``ALLREDUCE``, causing a deterministic
  NCCL collective-mismatch deadlock.

This module registers ``annotated_protein_synced`` as a strictly-additive
subclass (leaving ``annotated_protein_datamodule.py`` 100% untouched). It wraps
the greedy token-packing batch sampler in :class:`_SyncedLengthBatchSampler`,
which:
  1. Gives each rank an independent permutation seeded by
     ``(split_seed, epoch, rank)`` so every epoch is freshly shuffled.
  2. Synchronizes the exact batch count across all DDP ranks via
     ``dist.all_reduce(..., op=ReduceOp.MIN)`` before yielding, truncating the
     0-30 excess batches (<0.3% of an epoch) so EVERY rank executes the exact
     same number of steps on Epoch 0, Epoch 1, ..., Epoch N.
"""

from __future__ import annotations

import os
import random
from typing import Iterator, List

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler

from byprot.datamodules import register_datamodule
from byprot.datamodules.annotated_protein_datamodule import (
    AnnotatedProteinDataModule,
)


def _pack_length_batches(
    lens: List[int],
    max_tokens: int,
    shuffle: bool,
    seed: int,
) -> List[List[int]]:
    if shuffle:
        g = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
        indices = torch.randperm(len(lens), generator=g).tolist()
    else:
        indices = list(range(len(lens)))

    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0
    for i in indices:
        L = lens[i]
        new_max = max(cur_max, L)
        if cur and (len(cur) + 1) * new_max > max_tokens:
            batches.append(cur)
            cur = [i]
            cur_max = L
        else:
            cur.append(i)
            cur_max = new_max
    if cur:
        batches.append(cur)

    if shuffle:
        rng = random.Random(int(seed) ^ 0x5A5A5A5A)
        rng.shuffle(batches)
    return batches


def _sync_min_batch_count(local_count: int) -> int:
    """Return global minimum batch count across all initialized DDP ranks."""
    if not (dist.is_available() and dist.is_initialized()):
        return local_count
    backend = dist.get_backend()
    if backend == "nccl" and torch.cuda.is_available():
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        device = torch.device("cpu")
    t = torch.tensor([local_count], dtype=torch.long, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


class _SyncedLengthBatchSampler(Sampler[List[int]]):
    """Per-rank shuffled greedy-token batch sampler with DDP length sync."""

    def __init__(
        self,
        lens: List[int],
        max_tokens: int,
        shuffle: bool,
        shard_across_ranks: bool,
        base_seed: int = 42,
    ):
        self.lens = list(lens)
        self.max_tokens = int(max_tokens)
        self.shuffle = bool(shuffle)
        self.shard_across_ranks = bool(shard_across_ranks)
        self.base_seed = int(base_seed)
        self.epoch = 0
        self._cached_epoch = -1
        self._cached_batches: List[List[int]] = []
        # Pre-build epoch 0 so __len__() is exact before the first __iter__().
        self._build_for_epoch(0)

    def _get_rank(self) -> int:
        if not (self.shuffle and self.shard_across_ranks):
            return 0
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))

    def _build_for_epoch(self, epoch: int) -> List[List[int]]:
        if self._cached_epoch == epoch:
            return self._cached_batches
        rank = self._get_rank()
        seed = self.base_seed + epoch * 100003 + rank * 7919
        batches = _pack_length_batches(
            self.lens, self.max_tokens, shuffle=self.shuffle, seed=seed
        )
        if self.shuffle and self.shard_across_ranks:
            min_len = _sync_min_batch_count(len(batches))
            batches = batches[:min_len]
        self._cached_epoch = epoch
        self._cached_batches = batches
        return batches

    def __len__(self) -> int:
        return len(self._build_for_epoch(self.epoch))

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._build_for_epoch(self.epoch)
        self.epoch += 1
        return iter(batches)


@register_datamodule("annotated_protein_synced")
class AnnotatedProteinSyncedDataModule(AnnotatedProteinDataModule):
    """Drop-in DDP-safe subclass of :class:`AnnotatedProteinDataModule`."""

    def _make_loader(self, dataset, shuffle):
        shard = bool(
            shuffle and getattr(self.hparams, "shard_batches_across_ranks", False)
        )
        base_seed = int(getattr(self.hparams, "split_seed", 0)) + 42
        sampler = _SyncedLengthBatchSampler(
            lens=dataset.get_metadata_lens(),
            max_tokens=self.hparams.max_tokens,
            shuffle=shuffle,
            shard_across_ranks=shard,
            base_seed=base_seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=self.hparams.num_workers,
            collate_fn=self.collate,
        )
