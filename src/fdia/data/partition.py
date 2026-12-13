"""Client partitioning of the 700 training records only (IID or Dirichlet non-IID)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PartitionCfg, client_id
from ..seeding import rng


def partition_iid(train_idx: np.ndarray, k: int, seed: int) -> dict[str, np.ndarray]:
    perm = rng(seed).permutation(train_idx)
    return {client_id(i): np.sort(part) for i, part in enumerate(np.array_split(perm, k))}


def partition_dirichlet(train_idx: np.ndarray, keys: pd.Series, k: int, cfg: PartitionCfg,
                        seed: int) -> dict[str, np.ndarray]:
    """Per category of `keys`, split its records across clients with proportions ~ Dir(beta).
    Resample until every client has at least min_samples_per_client records."""
    g = rng(seed)
    cats = sorted(keys.loc[train_idx].unique())
    for _ in range(cfg.max_resample):
        buckets: list[list[int]] = [[] for _ in range(k)]
        for cat in cats:
            members = g.permutation(train_idx[keys.loc[train_idx].to_numpy() == cat])
            props = g.dirichlet(np.full(k, cfg.dirichlet_beta))
            cuts = (np.cumsum(props)[:-1] * len(members)).astype(int)
            for i, part in enumerate(np.split(members, cuts)):
                buckets[i].extend(part.tolist())
        if min(len(b) for b in buckets) >= cfg.min_samples_per_client:
            return {client_id(i): np.sort(np.array(b, dtype=int)) for i, b in enumerate(buckets)}
    raise RuntimeError(f"non-IID partition: no draw gave every client >= {cfg.min_samples_per_client} "
                       f"records in {cfg.max_resample} attempts (K={k}, beta={cfg.dirichlet_beta})")


def make_partition(train_idx: np.ndarray, metadata: pd.DataFrame, k: int, cfg: PartitionCfg,
                   seed: int) -> dict[str, np.ndarray]:
    if k not in cfg.allowed_num_clients:
        raise ValueError(f"num_clients={k} not supported; allowed {cfg.allowed_num_clients}")
    if cfg.mode == "iid":
        parts = partition_iid(train_idx, k, seed)
    else:
        keys = metadata[cfg.dirichlet_key].fillna(cfg.missing_key_label).astype(str)
        parts = partition_dirichlet(train_idx, keys, k, cfg, seed)
    assert_partition(parts, train_idx)
    return parts


def assert_partition(parts: dict[str, np.ndarray], train_idx: np.ndarray) -> None:
    allowed = set(train_idx.tolist())
    seen: set[int] = set()
    for cid, idx in parts.items():
        s = set(idx.tolist())
        if not s <= allowed:
            raise AssertionError(f"client {cid} holds non-training records")
        if s & seen:
            raise AssertionError(f"client {cid} shares records with another client")
        seen |= s
    if seen != allowed:
        raise AssertionError("partition does not cover the training set exactly once")
