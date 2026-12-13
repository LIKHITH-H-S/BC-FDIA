"""Synthetic validation suite for selecting the persistence benchmark pi (validation only).

Why: on the real validation scenarios the approved detector forms no candidate groups, so pi cannot be judged
there. This suite creates rounds in which candidate groups certainly exist, with known persistence patterns, and
runs the REAL detector on them. It never touches test seeds, test records, or real attack ground truth.

Per run (seeded from a validation seed; K clients, P-dim updates, R rounds, group size m = rule for K):
  honest update   u_k^t = a * c^t + e_k^t,   c^t, e_k^t ~ N(0, I);  a = 0.73 gives honest pairwise cos ~ 0.35
  true group G    (m clients): in its present rounds  u = a*c^t + b*v + s*e,  v fixed for the run (shared direction)
                  pattern "persistent": present every round; "intermittent": present 2 of every 3 rounds (1,1,0,...)
  accidental H    (m other clients): honest except in its burst rounds, where u = a*c^t + b*w^t + s*e with a fresh w^t
                  pattern "one_round": one burst round; "two_round": two consecutive burst rounds
  b = 2.0, s = 0.3. Runs alternate over the four (G pattern, H pattern) combinations by seed.
Labels: candidate groups matching G (Jaccard >= 0.5) are "true"; all other candidate groups are "not coordinated".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..seeding import rng

A_COMMON, B_SHARED, S_NOISE = 0.73, 2.0, 0.3


@dataclass
class SyntheticRun:
    seed: int
    client_ids: list[str]
    deltas: list[np.ndarray]           # one (K, P) array per round, rounds 1..R
    true_group: set[str]
    accidental_group: set[str]
    true_pattern: str
    accidental_pattern: str
    accidental_rounds: list[int]


def make_run(seed: int, k: int, p: int, rounds: int, m: int) -> SyntheticRun:
    g = rng(seed, 9001)
    ids = [f"c{i:02d}" for i in range(k)]
    perm = g.permutation(k)
    G, H = sorted(perm[:m].tolist()), sorted(perm[m:2 * m].tolist())
    true_pattern = "persistent" if seed % 2 == 0 else "intermittent"
    acc_pattern = "one_round" if (seed // 2) % 2 == 0 else "two_round"
    t0 = int(g.integers(4, rounds - 2))
    acc_rounds = [t0] if acc_pattern == "one_round" else [t0, t0 + 1]
    v = g.normal(size=p)
    out = []
    for t in range(1, rounds + 1):
        c = g.normal(size=p)
        D = A_COMMON * c + g.normal(size=(k, p))
        if true_pattern == "persistent" or (t - 1) % 3 != 2:
            for i in G:
                D[i] = A_COMMON * c + B_SHARED * v + S_NOISE * g.normal(size=p)
        if t in acc_rounds:
            w = g.normal(size=p)
            for i in H:
                D[i] = A_COMMON * c + B_SHARED * w + S_NOISE * g.normal(size=p)
        out.append(D)
    return SyntheticRun(seed, ids, out, {ids[i] for i in G}, {ids[i] for i in H}, true_pattern, acc_pattern, acc_rounds)
