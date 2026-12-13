"""Deterministic, independent random streams.

- The data stream (split, evaluation sets) depends only on split.data_seed.
- Run streams (partition, examples, attack, train, gnn) depend only on seeds.run_seed and
  the stream name, unless an explicit override is configured.

So changing the attack configuration never changes the split or the partition, and changing
data_seed never changes attacker selection. Stream ids are fixed labels that separate
streams, not tunable parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import Config

# Distinct stream labels. Numbers are arbitrary identifiers, not experimental values.
_DATA_STREAMS = {"split": 11, "eval_sets": 12, "ranges": 13}
_RUN_STREAMS = {"partition": 21, "examples": 22, "attack": 23, "train": 24, "gnn": 25, "init": 26, "eval": 27, "coordination": 28}


def _derive(seed: int, label: int) -> int:
    return int(np.random.SeedSequence([seed, label]).generate_state(1, dtype=np.uint32)[0])


@dataclass(frozen=True)
class SeedPlan:
    data_seed: int
    run_seed: int
    split: int
    eval_sets: int
    partition: int
    examples: int
    attack: int
    train: int
    gnn: int
    init: int
    eval: int
    coordination: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def seed_plan(cfg: Config) -> SeedPlan:
    ds, rs = cfg.split.data_seed, cfg.seeds.run_seed
    ov = cfg.seeds.overrides
    run = {name: (getattr(ov, name) if getattr(ov, name) is not None else _derive(rs, label))
           for name, label in _RUN_STREAMS.items()}
    return SeedPlan(data_seed=ds, run_seed=rs,
                    split=_derive(ds, _DATA_STREAMS["split"]),
                    eval_sets=_derive(ds, _DATA_STREAMS["eval_sets"]),
                    **run)


def rng(seed: int, *keys: int) -> np.random.Generator:
    """Generator for a stream, optionally specialised by integer keys (client index, round, ...)."""
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))
