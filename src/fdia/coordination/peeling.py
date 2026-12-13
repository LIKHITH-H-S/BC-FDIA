"""Candidate groups by dense-subgraph peeling (approved specification, Area 5, conditions 1-2).

Condition 1 (group membership, client-level)  [GUIDE]
    node i qualifies when 1 + deg(i) >= m, with m = max(group_min, ceil(log_base K)).
Candidate groups
    connected components of the graph restricted to qualifying nodes (BFS; component members sorted).
Condition 2 (dense connectivity, group-level)  [GUIDE range, REC procedure]
    rho(C) = 2|E(C)| / (|C|(|C|-1)); node density rho_i(C) = deg_C(i) / (|C| - 1).
    While |C| >= m and rho(C) < theta_rho: remove the member with the smallest
    (rho_i(C), weighted within-group degree Σ_{j in C} s_ij, client index)   <- tie-breaking, fully deterministic
    and recompute. C is accepted as a dense group when |C| >= m and rho(C) >= theta_rho.
Continuation
    After a component is processed, the members peeled off it (not in the accepted core) are split into connected
    components again (still restricted to qualifying nodes) and processed the same way, until no remaining
    component has at least m nodes. Accepted groups never share members.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .graph import SimilarityGraph


def qualifying(A: np.ndarray, m: int) -> np.ndarray:
    return (1 + A.sum(axis=1)) >= m


def components(nodes: list[int], A: np.ndarray) -> list[list[int]]:
    allowed, seen, out = set(nodes), set(), []
    for start in sorted(nodes):
        if start in seen:
            continue
        comp, q = [], deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in np.flatnonzero(A[u]):
                v = int(v)
                if v in allowed and v not in seen:
                    seen.add(v)
                    q.append(v)
        out.append(sorted(comp))
    return out


def density(C: list[int], A: np.ndarray) -> float:
    n = len(C)
    if n < 2:
        return 0.0
    sub = A[np.ix_(C, C)]
    return float(sub.sum()) / (n * (n - 1))      # sub counts each undirected edge twice


@dataclass
class PeelResult:
    groups: list[list[int]]
    candidates_examined: int          # components (incl. re-split remainders) with >= m members
    peel_log: list[dict]


def peel(C: list[int], g: SimilarityGraph, theta_rho: float, m: int, log: list[dict]) -> list[int] | None:
    C = sorted(C)
    while len(C) >= m:
        rho = density(C, g.A)
        if rho >= theta_rho:
            return C
        sub = g.A[np.ix_(C, C)]
        node_rho = sub.sum(axis=1) / (len(C) - 1)
        wdeg = np.where(sub, g.S[np.ix_(C, C)], 0.0).sum(axis=1)
        drop = min(range(len(C)), key=lambda t: (node_rho[t], wdeg[t], C[t]))
        log.append({"removed": C[drop], "from": list(C), "density_before": rho})
        C = C[:drop] + C[drop + 1:]
    return None


def find_dense_groups(g: SimilarityGraph, m: int, theta_rho: float) -> PeelResult:
    qual = [int(i) for i in np.flatnonzero(qualifying(g.A, m))]
    work = [c for c in components(qual, g.A) if len(c) >= m]
    groups, examined, log = [], 0, []
    while work:
        C = work.pop(0)
        examined += 1
        core = peel(C, g, theta_rho, m, log)
        rest = [x for x in C if core is None or x not in core]
        if core is not None:
            groups.append(core)
            work.extend(c for c in components(rest, g.A) if len(c) >= m)
            work.sort(key=lambda c: c[0])
    return PeelResult(sorted(groups, key=lambda c: c[0]), examined, log)
