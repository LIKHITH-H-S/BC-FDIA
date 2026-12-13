"""Executed definitions of M1-M8 and the leave-one-out variants (spec audit "Experimental fairness", Area 7).

  method  trust engine for exclusion  trust weight   extra exclusion triggers        GNN (p_k)   n_k
  M1      none                        1              none                            none        raw
  M2      M2 (raw 1/(1+d), never excl) T             none                            none        raw     rule A [DOC: R]
  M3      M3: T_cur < T_min(M3)        T_cur          none                            none        capped  rule C, p=0
  M4      M4: T_mem < T_min(M4)        T_mem          none                            none        capped  rule C, p=0
  M5      M5: + Var > tau_var          T_mem          none                            none        capped  rule C, p=0
  M6      M5                          T_mem          coordinated flag                none        capped  rule C, p=0
  M7      M5                          T_mem          p_k >= p_thr(G7)                G7 (coord features zeroed)
  M8      M5                          T_mem          coordinated flag, p_k >= p_thr  G8 (P3 indicators)
Leave-one-out (each = M8 with one component removed; same seeds, same calibration procedure):
  M8-no_memory          M3 rule on T_cur (+ M5 variance rule), weight T_cur
  M8-no_variance        M4 rule (no variance trigger)
  M8-no_coordination    no coordinated-flag trigger (the detector still runs: G8 needs its indicators and graph)
  M8-no_gnn             p_k = 0, no GNN trigger (decisions identical to M6 by construction)
  M8-no_coord_features  G7 instead of G8 inside M8
Weight a_k = 1[k in S] * n~_k * trust_k * (1 - p_k); n~_k = min(n_k, c * median_j n_j) for rule-C methods (M3-M8,
c = fl.n_samples_cap_factor = 2), n~_k = n_k for M1 and M2 (rule A / FedAvg exactly as in R). Normalised over S.
sum a_k <= epsilon -> previous global model kept (safe fallback).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MethodSpec:
    name: str
    trust: Optional[str]            # engine whose exclusion decision is used: None | M2 | M3 | M4 | M5
    signal: str                     # "one" | "T" | "T_cur" | "T_mem"
    variance_from_m5: bool = False  # M8-no_memory: variance trigger taken from the M5 record
    coordination: bool = False      # coordinated flag is an exclusion trigger
    gnn: Optional[str] = None       # G7 -> "M7" model, G8 -> "M8" model
    cap_n: bool = True

    @property
    def needs_trust(self) -> bool:
        return self.trust is not None

    @property
    def needs_coordination_observer(self) -> bool:      # GNN features/graph come from the P3 detector
        return self.coordination or self.gnn is not None

    @property
    def needs_thresholds(self) -> bool:
        return self.trust in ("M3", "M4", "M5")


METHODS: dict[str, MethodSpec] = {s.name: s for s in [
    MethodSpec("M1", None, "one", cap_n=False),
    MethodSpec("M2", "M2", "T", cap_n=False),
    MethodSpec("M3", "M3", "T_cur"),
    MethodSpec("M4", "M4", "T_mem"),
    MethodSpec("M5", "M5", "T_mem"),
    MethodSpec("M6", "M5", "T_mem", coordination=True),
    MethodSpec("M7", "M5", "T_mem", gnn="M7"),
    MethodSpec("M8", "M5", "T_mem", coordination=True, gnn="M8"),
    MethodSpec("M8-no_memory", "M3", "T_cur", variance_from_m5=True, coordination=True, gnn="M8"),
    MethodSpec("M8-no_variance", "M4", "T_mem", coordination=True, gnn="M8"),
    MethodSpec("M8-no_coordination", "M5", "T_mem", gnn="M8"),
    MethodSpec("M8-no_gnn", "M5", "T_mem", coordination=True),
    MethodSpec("M8-no_coord_features", "M5", "T_mem", coordination=True, gnn="M7"),
]}
