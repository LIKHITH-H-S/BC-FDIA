"""Phase P3 orchestration: coordination threshold calibration and M6-logged runs (aggregation stays FedAvg).

theta_rho : honest-only calibration runs (role = calibration, seeds `calibration.seeds`), see
            coordination/calibration.py.
pi        : judged ONLY on candidate dense groups (unit: candidate group-round, rounds >= W), because persistence
            only applies to groups that exist. Two validation sources:
              (a) real validation runs (role = validation, seeds `coordination.validation_seeds`, attacked scenarios
                  `coordination.validation_scenarios`), candidates labelled by Jaccard >= 0.5 with a true group;
              (b) the synthetic persistence suite (fdia.validation.synthetic_persistence) run through the real
                  detector, where candidate groups with known persistence patterns certainly exist.
            Source used for selection: (a) if it contains at least one true candidate group-round, else (b).
            Criterion: highest candidate-group F1 subject to false-coordination rate <= `pi_max_false_coordination`
            on non-true candidates; ties -> larger pi; if every candidate scores identically the tie is recorded and
            pi = max candidate (1.0). M6 client-level numbers on (a) are recorded for transparency, not used.
            No test seeds, test records or test ground truth are used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..attacks.ground_truth import build_ground_truth
import yaml

from ..config import Config, deep_merge, load_config
from ..coordination.calibration import DensityCalibrationObserver, select_density
from ..coordination.detector import CoordinationDetector
from ..coordination.group_size import min_group_size
from ..coordination.observer import CoordinationObserver
from ..eval.coordination_level import candidate_group_eval, evaluate_coordination
from ..fl.runner import ExperimentRunner
from ..io.writer import write_json
from ..seeding import seed_plan
from ..trust.engine import TrustEngine
from ..trust.observer import TrustObserver
from ..validation.synthetic_persistence import make_run
from ..trust.thresholds import load_thresholds, trust_signature
from .p0 import Prepared, make_run_id


def coordination_signature(cfg: Config) -> dict:
    c = cfg.coordination
    ts = {k: v for k, v in trust_signature(cfg).items() if k not in ("reference", "server_records")}
    # theta_rho and pi are properties of the client-client similarity graph and the detector, selected under the
    # median reference; server-reference runs reuse them (documented in P5).
    return {**ts, "group_log_base": c.group_log_base, "group_min": c.group_min, "kappa": c.kappa,
            "threshold_rule": "median+kappa*rawMAD", "persistence_window": c.persistence_window,
            "sync_quantile": c.sync_quantile, "sync_subsets": c.sync_subsets, "gate_z": c.gate_z,
            "max_group_share": c.max_group_share}


def coordination_calibration_path(root: Path, cfg: Config, tag: str = "",
                                  subdir: str = "calibration") -> Path:
    name = f"coordination_K{cfg.fl.num_clients}_{cfg.partition.mode}{('_' + tag) if tag else ''}.json"
    return root / cfg.run.output_dir / subdir / name


def _variant(cfg: Config, **changes) -> Config:
    data = cfg.model_dump()
    for dotted, val in changes.items():
        cur = data
        keys = dotted.split(".")
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = val
    return type(cfg).model_validate(data)


def _scenario_cfg(root: Path, cfg: Config, scenario: str, seed: int, role: str) -> Config:
    """Re-load a scenario overlay on top of cfg's non-attack settings."""
    base = cfg.model_dump(mode="json")
    base["attack"] = load_config(root / "config/default.yaml").attack.model_dump(mode="json")
    over = yaml.safe_load((root / "config/scenarios" / f"{scenario}.yaml").read_text()) or {}
    merged = deep_merge(base, over)
    merged["run"].update(role=role, scenario=scenario)
    merged["seeds"]["run_seed"] = seed
    merged["fl"].update(save_updates=False, save_global_models=False)
    return type(cfg).model_validate(merged)


def run_coordination_calibration(cfg: Config, root: Path, prepared: Prepared, tag: str = "",
                                 subdir: str = "calibration") -> tuple[Path, dict]:
    if not cfg.trust.calibration_file:
        raise ValueError("coordination calibration needs trust.calibration_file (M5 thresholds) first")
    c, k = cfg.coordination, cfg.fl.num_clients
    rounds = cfg.calibration.rounds or cfg.fl.rounds
    # 1) theta_rho, honest only
    seen, with_group = 0, {t: 0 for t in c.density_candidates}
    for seed in cfg.calibration.seeds:
        rc = _variant(_scenario_cfg(root, cfg, "clean", seed, "calibration"), **{"fl.rounds": rounds})
        obs = DensityCalibrationObserver(c, k, cfg.calibration.warmup_rounds)
        ExperimentRunner(rc, root, prepared, observers=[obs], phase="calibration").run(write=False)
        seen += obs.rounds_seen
        for t in c.density_candidates:
            with_group[t] += obs.rounds_with_group[t]
    theta = select_density(c, seen, with_group)
    # 2) pi: evaluated on candidate coordination groups only (see module docstring)
    th = load_thresholds(root / cfg.trust.calibration_file, cfg)
    W = c.persistence_window
    real = {p: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for p in c.pi_candidates}
    m6_client = {p: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for p in c.pi_candidates}
    real_candidates, per_run = 0, []
    for sc in c.validation_scenarios:
        for seed in c.validation_seeds:
            rc = _variant(_scenario_cfg(root, cfg, sc, seed, "validation"), **{"fl.rounds": rounds})
            rid = f"VAL_{make_run_id(rc)}"
            tobs = TrustObserver(rid, rc.trust, th)
            cobs = CoordinationObserver(rid, c, k, seed_plan(rc).coordination, theta["selected"],
                                        min(c.pi_candidates), tobs)
            runner = ExperimentRunner(rc, root, prepared, observers=[tobs, cobs], phase="validation")
            runner.run(write=False)
            gt = build_ground_truth(rc, rid, runner._plan, runner.bases, prepared.eval_sets, prepared.eval_files)
            tgs = [set(g["members"]) for g in gt.get("groups", [])]
            row = {"scenario": sc, "seed": seed}
            for p in c.pi_candidates:
                cg = candidate_group_eval(cobs.coordination_rounds, tgs, p, W)
                for key in real[p]:
                    real[p][key] += cg["confusion"][key]
                cm = evaluate_coordination(gt, cobs.coordination_rounds, pi=p)["m6_exclusion_vs_identity"]["confusion"]
                for key in m6_client[p]:
                    m6_client[p][key] += cm[key]
                row[f"pi={p:.4f}"] = {"candidate_groups": cg, "m6_client_confusion": cm}
            real_candidates += row[f"pi={min(c.pi_candidates):.4f}"]["candidate_groups"]["candidate_group_rounds"]
            per_run.append(row)
    synth = {p: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for p in c.pi_candidates}
    synth_runs = []
    blocked_by = {p: {"true_candidate_rounds": 0, "coord_3_persistence": 0, "coord_4_sync": 0, "gate": 0}
                  for p in c.pi_candidates}
    for seed in c.validation_seeds:
        sr = make_run(seed, k, c.pi_synthetic_dim, c.pi_synthetic_rounds, min_group_size(k, c))
        det = CoordinationDetector(c, k, seed, theta["selected"], min(c.pi_candidates))
        eng = TrustEngine("M5", cfg.trust.mad_scale, cfg.trust.epsilon, cfg.trust.alpha, cfg.trust.variance_window,
                          cfg.trust.r_min, None)
        recs = [det.observe(t, sr.client_ids, D, eng.observe(t, sr.client_ids, D))[0]
                for t, D in enumerate(sr.deltas, start=1)]
        row = {"seed": seed, "true_pattern": sr.true_pattern, "accidental_pattern": sr.accidental_pattern,
               "accidental_rounds": sr.accidental_rounds}
        for rd in recs:                                   # which condition blocks true candidate groups
            if rd["round"] < W:
                continue
            for gr in rd["groups"]:
                if len(set(gr["members"]) & sr.true_group) / len(set(gr["members"]) | sr.true_group) >= 0.5:
                    for p in c.pi_candidates:
                        blocked_by[p]["true_candidate_rounds"] += 1
                        for cond, ok in (("coord_3_persistence", gr["persistence_fraction"] >= p - 1e-12),
                                         ("coord_4_sync", gr["coord_4"]), ("gate", gr["coordination_gate"])):
                            blocked_by[p][cond] += 0 if ok else 1
        for p in c.pi_candidates:
            cg = candidate_group_eval(recs, [sr.true_group], p, W)
            for key in synth[p]:
                synth[p][key] += cg["confusion"][key]
            row[f"pi={p:.4f}"] = cg
        synth_runs.append(row)

    def score(pool):
        out = {}
        for p, cm in pool.items():
            prec = cm["tp"] / (cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 0.0
            rec = cm["tp"] / (cm["tp"] + cm["fn"]) if cm["tp"] + cm["fn"] else 0.0
            out[p] = {"confusion": cm, "candidate_group_rounds": sum(cm.values()),
                      "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                      "false_coordination_rate": cm["fp"] / (cm["fp"] + cm["tn"]) if cm["fp"] + cm["tn"] else 0.0}
        return out

    real_s, synth_s = score(real), score(synth)
    real_true = sum(real[min(c.pi_candidates)][x] for x in ("tp", "fn"))
    source = "real_validation" if real_true > 0 else "synthetic_validation"
    stats = real_s if source == "real_validation" else synth_s
    ok = [p for p in c.pi_candidates if stats[p]["false_coordination_rate"] <= c.pi_max_false_coordination]
    if ok:
        sel = max(ok, key=lambda p: (stats[p]["f1"], p))
    else:
        sel = min(c.pi_candidates, key=lambda p: (stats[p]["false_coordination_rate"], -stats[p]["f1"], -p))
    keyset = [(stats[p]["f1"], stats[p]["false_coordination_rate"]) for p in c.pi_candidates]
    tie = len(set(keyset)) == 1
    if tie:
        sel = max(c.pi_candidates)
    doc = {
        "kind": "coordination_calibration", "signature": coordination_signature(cfg),
        "trust_calibration_file": cfg.trust.calibration_file, "trust_calibration_sha256": th.sha256,
        "config_hash_coordination": hashlib.sha256(json.dumps(cfg.coordination.model_dump(mode="json"),
                                                              sort_keys=True).encode()).hexdigest(),
        "rounds": rounds,
        "density": {**theta, "seeds": list(cfg.calibration.seeds), "warmup_rounds": cfg.calibration.warmup_rounds,
                    "uses_attacker_labels": False, "uses_test_data": False},
        "persistence": {
            "window": W, "candidates": list(c.pi_candidates),
            "unit": "candidate dense group-round (rounds >= W); persistence only matters for groups that exist",
            "criterion": (f"max candidate-group F1 subject to false-coordination rate <= {c.pi_max_false_coordination} "
                          f"on non-true candidate groups; ties -> larger pi; full tie -> pi = {max(c.pi_candidates)}"),
            "selection_source": source,
            "real_validation": {"candidate_group_rounds": real_candidates, "true_candidate_group_rounds": real_true,
                                "per_candidate": {f"{p:.4f}": v for p, v in real_s.items()},
                                "m6_client_level_per_candidate_not_used_for_selection":
                                    {f"{p:.4f}": cm for p, cm in m6_client.items()},
                                "seeds": list(c.validation_seeds), "scenarios": list(c.validation_scenarios),
                                "per_run": per_run},
            "synthetic_validation": {"per_candidate": {f"{p:.4f}": v for p, v in synth_s.items()},
                                     "rounds": c.pi_synthetic_rounds, "dim": c.pi_synthetic_dim,
                                     "seeds": list(c.validation_seeds), "generator": "fdia.validation.synthetic_persistence",
                                     "true_candidates_failing_each_condition":
                                         {f"{p:.4f}": v for p, v in blocked_by.items()},
                                     "per_run": synth_runs},
            "selected": sel, "tie": tie, "constraint_met": bool(ok),
            "uses_validation_labels": True, "uses_test_data": False},
    }
    out = coordination_calibration_path(root, cfg, tag, subdir)
    write_json(out, doc)
    return out, doc


def load_coordination_thresholds(cfg: Config, root: Path) -> tuple[float, float, str | None, str | None]:
    c = cfg.coordination
    if c.calibration_file:
        path = root / c.calibration_file
        raw = path.read_bytes()
        doc = json.loads(raw)
        if doc.get("kind") != "coordination_calibration" or doc["signature"] != coordination_signature(cfg):
            raise ValueError(f"coordination calibration {path} does not match this configuration")
        theta, pi = doc["density"]["selected"], doc["persistence"]["selected"]
        src, sha = str(path), hashlib.sha256(raw).hexdigest()
    else:
        theta, pi, src, sha = None, None, None, None
    theta = c.density_threshold if c.density_threshold is not None else theta
    pi = c.persistence_pi if c.persistence_pi is not None else pi
    if theta is None or pi is None:
        raise ValueError("set coordination.calibration_file (or density_threshold and persistence_pi explicitly)")
    return theta, pi, src, sha


def run_m6(cfg: Config, root: Path, prepared: Prepared, write: bool = True):
    if not cfg.trust.calibration_file:
        raise ValueError("trust.calibration_file is required")
    th = load_thresholds(root / cfg.trust.calibration_file, cfg)
    theta, pi, src, sha = load_coordination_thresholds(cfg, root)
    rid = f"P3_{make_run_id(cfg)}"
    tobs = TrustObserver(rid, cfg.trust, th)
    cobs = CoordinationObserver(rid, cfg.coordination, cfg.fl.num_clients, seed_plan(cfg).coordination,
                                theta, pi, tobs, src, sha)
    runner = ExperimentRunner(cfg, root, prepared, observers=[tobs, cobs], phase="p3")
    return runner, runner.run(write=write)
