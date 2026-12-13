"""Conditions 3-4 and the deviation gate (approved specification, Area 5). No ground truth anywhere.

Condition 3 — temporal persistence (group-level)  [GUIDE W=3, REC formula]
    P(C) = (1/W) Σ_{t=r-W+1..r} 1[rho_t(C) >= theta_rho], where rho_t(C) is the density of the SAME member set in
    round t's graph. Matching rule: a group "persists" when exactly its members were densely connected in the
    earlier rounds' graphs (no fuzzy matching). Only rounds <= r are used; before round W the window is incomplete
    and missing rounds count as 0, so the condition cannot be met. Holds when P(C) >= pi.

Condition 4 — synchronized trust (group-level)  [GUIDE idea, REC test]
    For every round t in the window: std_{i in C}(z_i^t) <= tau_sync^t, where z is the P2 robust deviation z and
    tau_sync^t = q-quantile (q = 0.05, numpy linear) of std(z_S^t) over B = 200 random subsets S of size |C| drawn
    without replacement from all K clients with Generator(SeedSequence([coordination_seed, t, |C|])).
    std is the population std (ddof = 0). Degenerate cases: |C| < 2 -> condition false; window rounds that have
    no z (not yet observed) are skipped and the condition requires at least one evaluated round.

Gate — group mean update deviation (group-level)  [REC]
    D(C) = || mean_{i in C} Δ_i - median_{j not in C} Δ_j ||. For each non-member j, d'_j = || Δ_j - median_{l not in C} Δ_l ||.
    z_D = (D(C) - median(d')) / (gate_mad_scale * MAD(d') + gate_epsilon). Passes when z_D >= gate_z (3) and
    |C| <= floor(max_group_share * K) (50%). Current-round information only.
"""
from __future__ import annotations

import math

import numpy as np

from ..seeding import rng
from .peeling import density


def persistence(C: list[int], window_adjs: list[np.ndarray | None], theta_rho: float, W: int) -> tuple[int, float]:
    ok = sum(1 for A in window_adjs[-W:] if A is not None and density(C, A) >= theta_rho)
    return ok, ok / W


def sync_baseline(z: np.ndarray, size: int, n_subsets: int, q: float, seed: int, r: int) -> float:
    g = rng(seed, r, size)
    stds = [float(np.std(z[g.choice(z.size, size=size, replace=False)])) for _ in range(n_subsets)]
    return float(np.quantile(stds, q))


def synchronized(C: list[int], window_z: list[tuple[int, np.ndarray]], n_subsets: int, q: float,
                 seed: int) -> dict:
    if len(C) < 2:
        return {"holds": False, "evaluated_rounds": 0, "member_z_std": None, "sync_threshold": None, "per_round": []}
    per = []
    for r, z in window_z:
        s = float(np.std(z[C]))
        tau = sync_baseline(z, len(C), n_subsets, q, seed, r)
        per.append({"round": r, "member_z_std": s, "sync_threshold": tau, "ok": s <= tau})
    holds = bool(per) and all(p["ok"] for p in per)
    cur = per[-1] if per else {"member_z_std": None, "sync_threshold": None}
    return {"holds": holds, "evaluated_rounds": len(per), "member_z_std": cur["member_z_std"],
            "sync_threshold": cur["sync_threshold"], "per_round": per}


def deviation_gate(C: list[int], deltas: np.ndarray, mad_scale: float, eps: float, gate_z: float,
                   max_share: float, reference: np.ndarray | None = None) -> dict:
    """reference=None -> median update of non-members (main); else the server reference update (majority mode)."""
    k = deltas.shape[0]
    members = np.zeros(k, bool)
    members[C] = True
    non = deltas[~members]
    size_ok = len(C) <= math.floor(max_share * k)
    if non.shape[0] < 2:
        return {"group_mean_z": None, "size_ok": size_ok, "passes": False}
    ref = np.median(non, axis=0) if reference is None else np.asarray(reference, dtype=np.float64)
    D = float(np.linalg.norm(deltas[members].mean(axis=0) - ref))
    d_non = np.linalg.norm(non - ref, axis=1)
    med = float(np.median(d_non))
    mad = float(np.median(np.abs(d_non - med)))
    z = (D - med) / (mad_scale * mad + eps)
    return {"group_mean_z": float(z), "group_mean_distance": D, "size_ok": size_ok,
            "passes": bool(size_ok and z >= gate_z)}
