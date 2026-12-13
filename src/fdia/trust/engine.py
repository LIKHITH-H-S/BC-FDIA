"""Trust methods M2–M5 and reliability (approved specification, Area 4; methods table in the audit).

Input per round: client ids and their update vectors Δ_k received by the server. Nothing else: no
self-reported accuracy/loss, no labels, no attacker identities, no GNN or coordination outputs.

  M2  T_k = 1 / (1 + d_k)                    [DOC: R §3.4]   no exclusion, no memory, no variance
  M3  T_cur = 1 / (1 + max(0, z_k))          exclusion: T_cur < T_min
  M4  T_mem = α·T_mem_prev + (1-α)·T_cur     [GUIDE]  first observation initialises; exclusion: T_mem < T_min
  M5  M4 + Var over completed rounds of T_cur, stability = 1 - 4·Var,
      exclusion: T_mem < T_min  or  (completed rounds >= r_min and Var > tau_var)

Reliability (logged for M3–M5, never used in a P2 decision):
  (a + 1) / (n + 2), a = past rounds not excluded by this method's trust rules, n = past rounds observed,
  both counted over rounds 1..r-1 only, so the current decision never feeds its own input.

P2 logs decisions only. Aggregation remains FedAvg, so an "excluded" client still contributes this round.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .robust import robust_deviation, distances_to, median_reference

METHODS = ("M2", "M3", "M4", "M5")


@dataclass(frozen=True)
class Thresholds:
    T_min: Optional[float] = None
    T_susp: Optional[float] = None
    tau_var: Optional[float] = None
    tau_var_susp: Optional[float] = None


@dataclass
class _ClientState:
    T_mem: Optional[float] = None
    T_cur_hist: list = field(default_factory=list)
    observed: int = 0          # rounds observed before the current one
    not_excluded: int = 0      # of those, rounds not excluded by trust rules


def population_variance(values: list[float]) -> float:
    """(1/R) Σ (T_r - mean)^2, computed in float64 and clamped at 0 against rounding."""
    if len(values) < 1:
        return 0.0
    v = np.asarray(values, dtype=np.float64)
    return max(0.0, float(np.mean((v - v.mean()) ** 2)))


def stability_of(var: float) -> float:
    """1 - 4·Var; Var of values in [0, 1] is at most 0.25. Clamped to [0, 1] for float safety."""
    return float(min(1.0, max(0.0, 1.0 - 4.0 * var)))


class TrustEngine:
    def __init__(self, method: str, mad_scale: float, epsilon: float, alpha: float,
                 variance_window: str | int, r_min: int, thresholds: Thresholds | None):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.mad_scale, self.eps, self.alpha = method, mad_scale, epsilon, alpha
        self.window, self.r_min = variance_window, r_min
        self.th = thresholds or Thresholds()
        self.decide = thresholds is not None and method != "M2"
        if self.decide and self.th.T_min is None:
            raise ValueError(f"{method}: T_min is required to make exclusion decisions")
        if self.decide and method == "M5" and self.th.tau_var is None:
            raise ValueError("M5: tau_var is required")
        self._state: dict[str, _ClientState] = {}

    def _var_values(self, hist: list[float]) -> list[float]:
        return hist if self.window == "all" else hist[-int(self.window):]

    def observe(self, r: int, client_ids: list[str], deltas: np.ndarray, reference: np.ndarray | None = None
                ) -> list[dict]:
        deltas = np.asarray(deltas, dtype=np.float64)
        if deltas.shape[0] != len(client_ids):
            raise ValueError("one update per client required")
        if self.method == "M2":
            d = distances_to(deltas, median_reference(deltas) if reference is None else reference)
            return [{"client_id": c, "deviation": float(dk), "z": None, "T": float(1.0 / (1.0 + dk)),
                     "T_cur": None, "T_mem": None, "previous_T_mem": None, "alpha": None,
                     "trust_variance": None, "stability": None, "variance_threshold": None,
                     "variance_excluded": None, "reliability": None, "eligible_rounds": None,
                     "non_excluded_rounds": None, "excluded": False, "exclusion_reason": None,
                     "suspicious": None} for c, dk in zip(client_ids, d)]

        rd = robust_deviation(deltas, self.mad_scale, self.eps, reference)
        out = []
        for i, c in enumerate(client_ids):
            st = self._state.setdefault(c, _ClientState())
            t_cur = float(1.0 / (1.0 + max(0.0, rd.z[i])))
            st.T_cur_hist.append(t_cur)
            rec = {"client_id": c, "deviation": float(rd.deviation[i]), "z": float(rd.z[i]), "T": None,
                   "T_cur": t_cur, "T_mem": None, "previous_T_mem": None, "alpha": None,
                   "trust_variance": None, "stability": None, "variance_threshold": None,
                   "variance_excluded": None}
            reasons, susp = [], False
            if self.method == "M3":
                score = t_cur
            else:
                prev = st.T_mem
                st.T_mem = t_cur if prev is None else self.alpha * prev + (1 - self.alpha) * t_cur
                rec.update(T_mem=float(st.T_mem), previous_T_mem=prev, alpha=self.alpha)
                score = st.T_mem
            if self.decide:
                if score < self.th.T_min:
                    reasons.append("T_cur_below_T_min" if self.method == "M3" else "T_mem_below_T_min")
                if self.th.T_susp is not None and score < self.th.T_susp:
                    susp = True
            if self.method == "M5":
                var = population_variance(self._var_values(st.T_cur_hist))
                completed = len(st.T_cur_hist)
                var_ex = bool(self.decide and completed >= self.r_min and var > self.th.tau_var)
                rec.update(trust_variance=var, stability=stability_of(var),
                           variance_threshold=self.th.tau_var, variance_excluded=var_ex if self.decide else None)
                if var_ex:
                    reasons.append("variance_above_tau_var")
                if (self.decide and self.th.tau_var_susp is not None and completed >= self.r_min
                        and var > self.th.tau_var_susp):
                    susp = True
            excluded = bool(reasons)
            rec.update(reliability=(st.not_excluded + 1) / (st.observed + 2) if self.decide else None,
                       eligible_rounds=st.observed if self.decide else None,
                       non_excluded_rounds=st.not_excluded if self.decide else None,
                       excluded=excluded if self.decide else None,
                       exclusion_reason=("+".join(reasons) if reasons else None) if self.decide else None,
                       suspicious=(susp and not excluded) if self.decide else None)
            st.observed += 1
            st.not_excluded += 0 if excluded else 1
            out.append(rec)
        return out
