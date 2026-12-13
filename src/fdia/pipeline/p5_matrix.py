"""P5 experiment matrix (spec Area 11 run sets): calibrations, job lists, a resumable parallel runner, flat rows.

Run sets (all test-role; seeds 100-104, shifted 105-109):
  main         M1-M8 x {A, C, C_sub, clean, B/D/E x fractions 0.1-0.4} x {iid, non_iid} x 5 seeds, K=10
  shifted      M1-M8 x {A, B, C, C_sub, D, E} (default fractions, shifted overlay) x {iid, non_iid} x 5, K=10
  scale        M1-M8 x {A, B, C, D, E, clean} x iid x 5, K=20      (clean added [REC] as the K=20 baseline)
  majority     F x K{5,10} x iid x 5: M2-M8 x reference {median, server}, M1 once;  + clean K=5, M1-M8 [REC]
  loo          5 leave-one-out variants of M8 x {A, B, C, D, E, F} x {iid, non_iid} x 5, K=10
  sensitivity  M8 x {C, D} x 7 non-default settings x iid x 5, K=10 (default = main runs)
Calibration (honest-only seeds 200-219, never test data):
  K=10 iid/non_iid: the P4-tagged trust + coordination calibrations (theta_rho honest-only, pi on validation seeds)
  K=5, K=20 iid   : trust calibration + honest-only theta_rho; pi = 1.0 from the K=10 validation selection [REC]
  server reference: trust calibration with the server-reference hook (K=5, K=10 iid); theta_rho/pi as median
  sensitivity     : alpha / variance window -> trust recalibrated; kappa / log base -> theta_rho recalibrated;
                    pi = 2/3 set explicitly. Main configuration unchanged.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from pathlib import Path

from ..config import Config, load_config
from ..coordination.calibration import DensityCalibrationObserver, select_density
from ..fl.runner import ExperimentRunner
from ..io.writer import write_json
from ..trust.calibration import calibrate
from .p0 import make_run_id, prepare
from .p3 import _scenario_cfg, _variant

M18 = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]
LOO = ["M8-no_memory", "M8-no_variance", "M8-no_coordination", "M8-no_gnn", "M8-no_coord_features"]
SWEPT = ["B_independent", "D_on_off", "E_stealthy"]
FRACTIONS = [0.1, 0.2, 0.3, 0.4]
TEST, SHIFTED = [100, 101, 102, 103, 104], [105, 106, 107, 108, 109]
SENS = {"alpha=0.5": {"trust.alpha": 0.5}, "alpha=0.9": {"trust.alpha": 0.9},
        "pi=2/3": {"coordination.persistence_pi": 2 / 3},
        "log_base=e": {"coordination.group_log_base": "e"},
        "variance_window=10": {"trust.variance_window": 10},
        "kappa=2.5": {"coordination.kappa": 2.5}, "kappa=3.5": {"coordination.kappa": 3.5}}
CAL = "results/calibration"


def base_cfg(root: Path, scenario: str, seed: int, role: str, k: int, partition: str, extra: dict) -> Config:
    ov = {"run.scenario": scenario, "seeds.run_seed": seed, "run.role": role, "partition.mode": partition,
          "fl.num_clients": k, "fl.save_updates": False, "fl.save_global_models": False}
    ov.update(extra)
    overlays = [root / "config/scenarios" / f"{scenario}.yaml"]
    if role == "shifted_test":
        overlays.append(root / "config/scenarios/shifted.yaml")
    return load_config(root / "config/default.yaml", overlays, ov)


# ------------------------------------------------------------------------------------------------ calibration
def _trust_file(root, k, part, tag, extra) -> str:
    rel = f"{CAL}/K{k}_{part}_{tag}.json"
    if not (root / rel).exists():
        cfg = base_cfg(root, "clean", 200, "calibration", k, part, extra)
        prepared = prepare(cfg, root, write=False)
        hooks = None
        if cfg.trust.reference == "server":
            from .p5 import build_components                      # server-reference hook only
            def hooks(rc):
                return [h for h in build_components(
                    rc.model_copy(update={"method": rc.method.model_copy(update={"name": "M1"})}),
                    root, prepared, "cal", None)[1] if type(h).__name__ == "ServerReference"]
        calibrate(cfg, root, prepared, root / rel, ExperimentRunner, hooks)
    return rel


def _density(root, k, part, tag, extra, trust_rel) -> dict:
    rel = f"{CAL}/density_K{k}_{part}_{tag}.json"
    if not (root / rel).exists():
        cfg = base_cfg(root, "clean", 200, "calibration", k, part, {**extra, "trust.calibration_file": trust_rel})
        prepared = prepare(cfg, root, write=False)
        c = cfg.coordination
        seen, with_group = 0, {t: 0 for t in c.density_candidates}
        for seed in cfg.calibration.seeds:
            rc = _variant(_scenario_cfg(root, cfg, "clean", seed, "calibration"),
                          **{"fl.rounds": cfg.calibration.rounds or cfg.fl.rounds})
            obs = DensityCalibrationObserver(c, k, cfg.calibration.warmup_rounds)
            ExperimentRunner(rc, root, prepared, observers=[obs], phase="calibration").run(write=False)
            seen += obs.rounds_seen
            for t in c.density_candidates:
                with_group[t] += obs.rounds_with_group[t]
        write_json(root / rel, {"kind": "density_calibration", "honest_only": True, "uses_test_data": False,
                                "K": k, "partition": part, "kappa": c.kappa, "group_log_base": c.group_log_base,
                                "seeds": list(cfg.calibration.seeds), **select_density(c, seen, with_group)})
    return json.loads((root / rel).read_text())


def cal_overrides(root: Path, k: int, part: str, reference: str = "median", setting: str = "main") -> dict:
    """Calibration overrides for one configuration; computes missing honest-only calibrations."""
    extra = dict(SENS.get(setting, {}))
    if reference == "server":
        extra["trust.reference"] = "server"
    main_coord = f"{CAL}/coordination_K10_{part}_p4.json"
    if k == 10 and reference == "median" and setting == "main":
        return {"trust.calibration_file": f"{CAL}/K10_{part}_p4.json", "coordination.calibration_file": main_coord}
    trust_tags = {"alpha=0.5": "p5_alpha0.5", "alpha=0.9": "p5_alpha0.9", "variance_window=10": "p5_win10"}
    if k == 10 and reference == "median" and setting not in trust_tags:
        trust_rel = f"{CAL}/K10_{part}_p4.json"
    else:
        tag = trust_tags.get(setting, "p5") + ("_server" if reference == "server" else "")
        trust_rel = _trust_file(root, k, part, tag, {kk: v for kk, v in extra.items() if kk.startswith("trust.")})
    out = {**extra, "trust.calibration_file": trust_rel}
    main = json.loads((root / main_coord).read_text()) if (root / main_coord).exists() else None
    pi_main = main["persistence"]["selected"] if main else 1.0
    if k == 10 and setting in ("kappa=2.5", "kappa=3.5", "log_base=e"):
        d = _density(root, k, part, f"p5_{setting.replace('=', '')}",
                     {kk: v for kk, v in extra.items() if kk.startswith("coordination.")}, trust_rel)
        out.update({"coordination.density_threshold": d["selected"], "coordination.persistence_pi": pi_main})
    elif k == 10:
        out.update({"coordination.density_threshold": main["density"]["selected"],
                    "coordination.persistence_pi": extra.get("coordination.persistence_pi", pi_main)})
    else:
        d = _density(root, k, part, "p5", {}, trust_rel)
        out.update({"coordination.density_threshold": d["selected"], "coordination.persistence_pi": pi_main})
    return out


# ------------------------------------------------------------------------------------------------ jobs
def _job(set_name, method, scenario, seed, k=10, partition="iid", fraction=None, role="test", reference="median",
         setting="main"):
    return {"set": set_name, "method": method, "scenario": scenario, "seed": seed, "K": k, "partition": partition,
            "fraction": fraction, "role": role, "reference": reference, "setting": setting}


def jobs(set_name: str) -> list[dict]:
    J = []
    if set_name == "main":
        for part in ("iid", "non_iid"):
            for seed in TEST:
                for m in M18:
                    for sc in ("clean", "A_single", "C_coordinated", "C_sub"):
                        J.append(_job("main", m, sc, seed, 10, part))
                    for sc in SWEPT:
                        for f in FRACTIONS:
                            J.append(_job("main", m, sc, seed, 10, part, f))
    elif set_name == "shifted":
        for part in ("iid", "non_iid"):
            for seed in SHIFTED:
                for m in M18:
                    for sc in ("A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy"):
                        J.append(_job("shifted", m, sc, seed, 10, part, role="shifted_test"))
    elif set_name == "scale":
        for seed in TEST:
            for m in M18:
                for sc in ("clean", "A_single", "B_independent", "C_coordinated", "D_on_off", "E_stealthy"):
                    J.append(_job("scale", m, sc, seed, 20))
    elif set_name == "majority":
        for seed in TEST:
            for k in (5, 10):
                J.append(_job("majority", "M1", "F_majority", seed, k))
                for m in M18[1:]:
                    for ref in ("median", "server"):
                        J.append(_job("majority", m, "F_majority", seed, k, reference=ref))
            for m in M18:
                J.append(_job("majority", m, "clean", seed, 5))
    elif set_name == "loo":
        for part in ("iid", "non_iid"):
            for seed in TEST:
                for m in LOO:
                    for sc in ("A_single", "B_independent", "C_coordinated", "D_on_off", "E_stealthy", "F_majority"):
                        J.append(_job("loo", m, sc, seed, 10, part))
                J.append(_job("loo", "M8", "F_majority", seed, 10, part))   # paired M8 reference for F (no main run)
    elif set_name == "sensitivity":
        for seed in TEST:
            for st in SENS:
                for sc in ("C_coordinated", "D_on_off"):
                    J.append(_job("sensitivity", "M8", sc, seed, 10, "iid", setting=st))
    else:
        raise ValueError(set_name)
    return J


def job_cfg(root: Path, job: dict, cal: dict) -> Config:
    extra = {"method.name": job["method"], **cal}
    if job["fraction"] is not None:
        extra["attack.attacker_fraction"] = job["fraction"]
    return base_cfg(root, job["scenario"], job["seed"], job["role"], job["K"], job["partition"], extra)


def cal_key(job) -> tuple:
    return (job["K"], job["partition"], job["reference"], job["setting"])


# ------------------------------------------------------------------------------------------------ rows
def flat_row(job: dict, meta: dict, m: dict) -> dict:
    rl, cl = m["record_level"], m["client_level"]
    av = cl.get("active_view") or {}
    iv = cl.get("identity_view") or {}
    co, gn = m.get("coordination") or {}, m.get("gnn") or {}
    tr = cl.get("trust") or {}
    return {**job, "run_id": meta["run_id"], "config_hash": meta["config_hash"],
            "final_model_sha256": meta["final_global_model_sha256"],
            "num_attackers": cl["num_attackers"], "mean_active_attackers": cl["mean_active_attackers_per_round"],
            "record_f1": rl["f1"], "record_balanced_accuracy": rl["balanced_accuracy"], "record_accuracy": rl["accuracy"],
            "record_loss": rl["loss"], "record_roc_auc": rl["roc_auc"], "asr": rl["attack_success_rate"],
            "client_f1": av.get("f1"), "client_precision": av.get("precision"), "client_recall": av.get("recall"),
            "client_roc_auc": av.get("roc_auc"), "client_pr_auc": av.get("pr_auc"),
            "client_f1_identity": iv.get("f1"), "honest_fpr": cl.get("honest_fpr"),
            "attacker_detection_rate": cl.get("attacker_detection_rate"),
            "attacker_exclusion_rate": cl.get("attacker_exclusion_rate"),
            "detection_latency": cl.get("detection_latency_rounds"),
            "attacker_weight_share": cl["attacker_weight_share"], "fallback_rounds": cl["fallback_rounds"],
            "mean_trust_honest": (tr.get("trust") or {}).get("honest"),
            "mean_trust_attacker": (tr.get("trust") or {}).get("attacker_active"),
            "mean_stability_honest": (tr.get("stability") or {}).get("honest"),
            "mean_stability_attacker": (tr.get("stability") or {}).get("attacker_active"),
            "mean_reliability_honest": (tr.get("reliability") or {}).get("honest"),
            "mean_reliability_attacker": (tr.get("reliability") or {}).get("attacker_active"),
            "coord_flagged_groups": co.get("coordinated_groups_flagged"), "coord_group_precision": co.get("group_precision"),
            "coord_group_recall": co.get("group_recall"), "coord_honest_false_rate": co.get("honest_false_coordination_rate"),
            "coord_candidate_components": co.get("candidate_components"), "coord_dense_groups": co.get("dense_groups"),
            "gnn_roc_auc": (gn.get("all_rounds") or {}).get("roc_auc"), "gnn_pr_auc": (gn.get("all_rounds") or {}).get("pr_auc"),
            "gnn_f1": (gn.get("all_rounds") or {}).get("f1"), "gnn_fpr": (gn.get("all_rounds") or {}).get("fpr"),
            "gnn_precision": (gn.get("all_rounds") or {}).get("precision"), "gnn_recall": (gn.get("all_rounds") or {}).get("recall"),
            "seconds": m["cost"]["seconds_total"]}


# ------------------------------------------------------------------------------------------------ runner
def canonical_prepared(root: Path, k: int, partition: str):
    """Data split, scaling and evaluation sets for every P5 run, built from the DEFAULT attack parameters
    (spec: identical evaluation sets across all scenarios and methods). Scenario overlays (e.g. shifted parameters)
    change client attacks only, never the evaluation records."""
    return prepare(base_cfg(root, "clean", TEST[0], "test", k, partition, {}), root, write=False)


_STATE = {}


def _init(root, models, cals):
    _STATE.update(root=Path(root), models=models, cals=cals, prepared={})


def _work(job: dict) -> dict:
    from .p5 import run_p5
    root = _STATE["root"]
    cfg = job_cfg(root, job, _STATE["cals"][cal_key(job)])
    key = (job["K"], job["partition"])
    if key not in _STATE["prepared"]:
        _STATE["prepared"][key] = canonical_prepared(root, *key)
    out_dir = root / "results/p5/runs" / job["set"]
    res = run_p5(cfg, root, _STATE["prepared"][key], _STATE["models"], out_dir, job["set"], job["setting"])
    return flat_row(job, res["meta"], res["metrics"])


def run_set(root: Path, set_name: str, models: dict, workers: int = 2, log=print, limit: int | None = None) -> Path:
    J = jobs(set_name)[:limit] if limit else jobs(set_name)
    cals = {}
    for j in J:
        if cal_key(j) not in cals:
            cals[cal_key(j)] = cal_overrides(root, *cal_key(j))
    idx = root / "results/p5/index" / f"{set_name}.jsonl"
    idx.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if idx.exists():
        for line in idx.read_text().splitlines():
            r = json.loads(line)
            done.add(r["run_id"])
    todo = []
    for j in J:
        rid = f"{j['method'].replace('-', '_')}_{make_run_id(job_cfg(root, j, cals[cal_key(j)]))}"
        if rid not in done:
            todo.append(j)
    log(f"{set_name}: {len(J)} jobs, {len(J) - len(todo)} already done, {len(todo)} to run")
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(str(root), models, cals)) as pool, \
            idx.open("a") as fh:
        for n, row in enumerate(pool.imap_unordered(_work, todo, chunksize=1), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                log(f"{set_name}: {n}/{len(todo)} in {el:.0f}s (eta {el / n * (len(todo) - n):.0f}s)")
    return idx
