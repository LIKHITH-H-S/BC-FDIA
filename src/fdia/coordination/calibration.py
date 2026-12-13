"""Honest-only selection of the density threshold theta_rho (approved specification, Area 5).

For every honest-only calibration run (no attackers, role = calibration) and every round from warmup on, the
similarity graph is built and dense-subgraph peeling is run once per candidate theta_rho in 0.70-0.85.
false_group_rate(theta) = share of those rounds with at least one accepted dense group (conditions 1-2).
Selection: the smallest candidate with false_group_rate <= density_max_false_rate; if none qualifies, the largest
candidate (0.85), flagged `constraint_met: false`. No attacker labels, attacked runs or test data are used.
"""
from __future__ import annotations

import numpy as np

from ..config import CoordinationCfg
from .graph import build_graph
from .group_size import min_group_size
from .peeling import find_dense_groups


class DensityCalibrationObserver:
    histories: dict = {}

    def __init__(self, cfg: CoordinationCfg, k: int, warmup: int):
        self.cfg, self.m, self.warmup = cfg, min_group_size(k, cfg), warmup
        self.rounds_seen = 0
        self.rounds_with_group = {t: 0 for t in cfg.density_candidates}

    def on_round_state(self, st) -> None:
        if st.round < self.warmup:
            return
        ups = sorted(st.updates, key=lambda u: u.client_id)
        g = build_graph(np.stack([u.delta.numpy().astype(np.float64) for u in ups]), self.cfg.kappa)
        self.rounds_seen += 1
        for t in self.cfg.density_candidates:
            if find_dense_groups(g, self.m, t).groups:
                self.rounds_with_group[t] += 1

    def write(self, out_dir):
        return {}


def select_density(cfg: CoordinationCfg, rounds_seen: int, with_group: dict[float, int]) -> dict:
    rates = {f"{t:.2f}": (with_group[t] / rounds_seen if rounds_seen else None) for t in cfg.density_candidates}
    ok = [t for t in sorted(cfg.density_candidates) if rounds_seen and with_group[t] / rounds_seen <= cfg.density_max_false_rate]
    sel = ok[0] if ok else max(cfg.density_candidates)
    return {"candidates": list(cfg.density_candidates), "false_group_rate": rates, "rounds_evaluated": rounds_seen,
            "criterion": f"smallest candidate with honest false-group rate <= {cfg.density_max_false_rate}",
            "selected": sel, "constraint_met": bool(ok)}
