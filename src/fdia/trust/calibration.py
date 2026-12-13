"""Honest-only calibration of trust thresholds (approved specification, Area 4 and audit).

Procedure, per (K, partition):
  1. Run the clean FL engine (no malicious clients, role = calibration) for each calibration seed.
  2. Record every client's trust signals from round `warmup_rounds` onward:
       M3 -> T_cur,  M4/M5 -> T_mem,  M5 -> Var (only once completed rounds >= r_min).
  3. Select T_min = q(T_min), T_susp = q(T_susp) of the honest trust distribution, and
     tau_var = q(tau_var), tau_var_susp = q(tau_var_susp) of the honest variance distribution
     (numpy linear-interpolation quantiles; levels from config). Candidate values at the configured
     candidate quantiles are stored alongside the selection.
No attacker labels, attacked runs, validation/test labels or test seeds are involved.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import Config
from ..io.writer import write_json
from .observer import TrustObserver
from .thresholds import trust_signature


def _summary(values: list[float], cands: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "candidates": {f"{q:g}": float(np.quantile(v, q)) for q in cands}}


def calibrate(base_cfg: Config, root: Path, prepared, out_file: Path, runner_cls, hooks_factory=None) -> dict:
    """hooks_factory(cfg) -> extra pre-trust hooks (P5: the server-reference hook for reference = server)."""
    c = base_cfg.calibration
    rounds = c.rounds or base_cfg.fl.rounds
    if base_cfg.attack.type != "none":
        raise ValueError("calibration runs must be honest-only (attack.type = none)")
    signals = {"M3": [], "M4": [], "M5_T": [], "M5_var": []}
    for seed in c.seeds:
        cfg = base_cfg.model_copy(deep=True)
        cfg.seeds.run_seed = seed
        cfg.run.role = "calibration"
        cfg.fl.rounds = rounds
        cfg.trust.methods = ["M3", "M4", "M5"]
        cfg.fl.save_updates = cfg.fl.save_global_models = False
        obs = TrustObserver(f"calibration_s{seed}", cfg.trust, None)
        rcfg = type(cfg).model_validate(cfg.model_dump())
        runner_cls(rcfg, root, prepared, observers=[*(hooks_factory(rcfg) if hooks_factory else []), obs],
                   phase="calibration").run(write=False)
        w = c.warmup_rounds
        signals["M3"] += obs.histories["M3"].values("T_cur", w)
        signals["M4"] += obs.histories["M4"].values("T_mem", w)
        signals["M5_T"] += obs.histories["M5"].values("T_mem", w)
        signals["M5_var"] += obs.histories["M5"].values("trust_variance", max(w, base_cfg.trust.r_min))
    q, cands = c.quantiles, c.candidate_quantiles

    def tsel(vals):
        return {"T_min": float(np.quantile(vals, q["T_min"])), "T_susp": float(np.quantile(vals, q["T_susp"]))}

    doc = {
        "kind": "honest_only_calibration",
        "signature": trust_signature(base_cfg),
        "seeds": list(c.seeds), "rounds": rounds, "warmup_rounds": c.warmup_rounds,
        "quantile_levels": q, "candidate_quantiles": cands,
        "uses_attacker_labels": False, "uses_test_data": False, "attack_type": "none",
        "methods": {
            "M3": {"signal": "T_cur", "selected": tsel(signals["M3"]), "distribution": _summary(signals["M3"], cands)},
            "M4": {"signal": "T_mem", "selected": tsel(signals["M4"]), "distribution": _summary(signals["M4"], cands)},
            "M5": {"signal": "T_mem and trust_variance",
                   "selected": {**tsel(signals["M5_T"]),
                                "tau_var": float(np.quantile(signals["M5_var"], q["tau_var"])),
                                "tau_var_susp": float(np.quantile(signals["M5_var"], q["tau_var_susp"]))},
                   "distribution": _summary(signals["M5_T"], cands),
                   "variance_distribution": _summary(signals["M5_var"], cands)},
        },
    }
    write_json(out_file, doc)
    return doc
