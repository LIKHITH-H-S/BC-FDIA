"""One fixed train/validation/test split, determined only by split.data_seed."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ..config import SplitCfg
from ..seeding import rng


@dataclass(frozen=True)
class Split:
    train: np.ndarray   # base_row_index values, sorted
    val: np.ndarray
    test: np.ndarray

    def as_dict(self) -> dict[str, list[int]]:
        return {k: getattr(self, k).tolist() for k in ("train", "val", "test")}

    def digest(self) -> str:
        return hashlib.sha256(repr(self.as_dict()).encode()).hexdigest()


def make_split(n_rows: int, cfg: SplitCfg, split_seed: int) -> Split:
    if cfg.train + cfg.val + cfg.test != n_rows:
        raise ValueError("split sizes do not sum to the number of unique rows")
    perm = rng(split_seed).permutation(n_rows)
    tr = np.sort(perm[: cfg.train])
    va = np.sort(perm[cfg.train: cfg.train + cfg.val])
    te = np.sort(perm[cfg.train + cfg.val:])
    split = Split(tr, va, te)
    assert_disjoint(split, n_rows)
    return split


def assert_disjoint(split: Split, n_rows: int) -> None:
    a, b, c = set(split.train.tolist()), set(split.val.tolist()), set(split.test.tolist())
    if a & b or a & c or b & c:
        raise AssertionError("train/val/test overlap")
    if len(a | b | c) != n_rows:
        raise AssertionError("split does not cover every row exactly once")
