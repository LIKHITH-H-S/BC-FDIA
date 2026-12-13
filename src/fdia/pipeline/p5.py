"""Phase P5: the integrated pipeline  Trust -> Coordination -> GNN -> Decision -> Aggregation -> ledger-ready record.

One run = one method on one (scenario, K, partition, seed[, reference, setting]). Every method gets byte-identical
client data, attacker ids, attack draws and initial weights for the same seed: all seed streams derive from
seeds.run_seed only (never from the method), and the method name changes only the decider.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..attacks.ground_truth import build_ground_truth
from ..config import Config, config_hash
from ..coordination.observer import CoordinationObserver
from ..decision.decider import Decider
from ..decision.methods import METHODS
from ..eval.coordination_level import evaluate_coordination
from ..eval.p5_level import client_level, coordination_metrics, record_level
from ..fl.canonical import CanonicalOrder
from ..fl.client import LocalTrainer, TrainSettings
from ..fl.model import build_model, tensor_sha256
from ..fl.reference import ServerReference, server_records
from ..fl.runner import ExperimentRunner
from ..gnn.observer import GNNInferenceObserver
from ..gnn.train import node_metrics
from ..io.writer import write_json
from ..seeding import seed_plan
from ..trust.observer import TrustObserver
from ..similarity import WINDOW as SIM_WINDOW, SimilarityObserver
from ..similarity.graph import MIN_SIMILARITY
from ..trust.voltage import VoltageTrust
from ..trust.thresholds import load_thresholds
from .p0 import Prepared, make_run_id
from .p3 import load_coordination_thresholds

LEDGER_SCHEMA = "p5-round-record-v1"


def safe(name: str) -> str:
    return name.replace("-", "_")


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_components(cfg: Config, root: Path, prepared: Prepared, run_id: str, models: dict | None,
                     fixed_similarity_threshold: float | None = None, voltage_trust: bool = False,
                     rolling_similarity: bool = False, client_gnn: bool = False,
                     trust_only: bool = False):
    """Assemble the validated components for a run.

    `fixed_similarity_threshold` is used only by the primary demonstration, which builds graph edges at an
    absolute cosine-similarity threshold. Left at None - as every research call leaves it - the approved
    calibrated rule applies, unchanged. It is deliberately a parameter rather than a config field: adding a
    field to Config would alter `config_hash` for every run and so change all 2,570 stored P5 run ids.

    `rolling_similarity` turns on the finalized architecture's similarity and graph layers: the rolling
    5-round pairwise cosine history, and a client graph rebuilt from it every round with the 0.30
    inclusive eligibility and the per-source top-K = min(4, K - 1) rule. With it on, neither the fixed
    0.8 rule nor the calibrated median + kappa*MAD rule runs, and `fixed_similarity_threshold` is
    ignored. Left off, the earlier rules apply unchanged so the stored matrix still reproduces.

    `client_gnn` selects the finalized architecture's 3-feature client-level GNN, loaded from its own
    directory. It requires `rolling_similarity`, since two of its three features come from that layer.

    `voltage_trust` selects the finalized architecture's client trust: T_k = 1 / (1 + mean|V - 230|) over
    the client's own local training records. It is a parameter for the same reason. Left False, the earlier
    update-deviation engines run instead, so the stored experiment matrix, its calibration and the
    evaluation baselines keep reproducing exactly until they are rebuilt in a later step.
    """
    spec = METHODS[cfg.method.name]
    if client_gnn and not rolling_similarity:
        raise ValueError("the client-level GNN needs the rolling similarity layer")
    hooks, info = [CanonicalOrder()], {"calibration": {}}
    if cfg.trust.reference == "server":
        X, y, ids = server_records(prepared, cfg)
        trainer = LocalTrainer(TrainSettings(cfg.fl.local_epochs, cfg.fl.learning_rate, cfg.fl.batch_size))
        template = build_model(len(prepared.unique.feature_columns), cfg.fl.hidden_layers, seed_plan(cfg).init)
        hooks.append(ServerReference(X, y, ids, trainer, template, seed_plan(cfg).train, cfg.fl.num_clients))
        info["server_reference_records"] = ids
    tobs = cobs = gobs = None
    p_thr = p_susp = None
    if spec.needs_trust:
        th = None
        if spec.needs_thresholds or spec.needs_coordination_observer:
            th = load_thresholds(root / cfg.trust.calibration_file, cfg)
            info["calibration"]["trust"] = {"file": th.source, "sha256": th.sha256}
        tobs = TrustObserver(run_id, cfg.trust, th, voltage=VoltageTrust() if voltage_trust else None)
        info["trust_source"] = tobs.source
        hooks.append(tobs)
    sobs = None
    if rolling_similarity:
        # Must precede the coordination observer in the hook list: the graph for round r is built from a
        # history that already contains round r.
        sobs = SimilarityObserver(run_id, SIM_WINDOW)
        hooks.append(sobs)
        info["rolling_similarity"] = {"window": SIM_WINDOW, "min_similarity": MIN_SIMILARITY,
                                      "top_k_rule": "min(4, K - 1)"}
    if spec.needs_coordination_observer:
        theta, pi, src, sha = load_coordination_thresholds(cfg, root)
        info["calibration"]["coordination"] = {"file": src, "sha256": sha, "theta_rho": theta, "pi": pi}
        cobs = CoordinationObserver(run_id, cfg.coordination, cfg.fl.num_clients, seed_plan(cfg).coordination,
                                    theta, pi, tobs, src, sha,
                                    fixed_similarity_threshold=(None if sobs is not None
                                                                else fixed_similarity_threshold),
                                    rolling=(sobs.rolling if sobs is not None else None))
        hooks.append(cobs)
    if spec.gnn and client_gnn:
        # The finalized architecture's client-level GNN: three node features over the Step 3 graph.
        # The 12-feature model under results/p4/gnn is never loaded here; `load_client_model` refuses a
        # checkpoint of the wrong input width rather than reshaping it.
        from ..gnn.client_features import FEATURES as C_FEATURES, NUM_FEATURES
        from ..gnn.client_observer import ClientInferenceObserver
        from .p16_gnn3 import MODEL_DIR, load_model as load_client_model
        gdir = root / MODEL_DIR
        model, scaler, th_g = load_client_model(gdir)
        p_thr, p_susp = th_g["p_thr"], th_g["p_susp"]
        info["gnn"] = {"variant": "client-level (3 features)", "features": list(C_FEATURES),
                       "num_node_features": NUM_FEATURES, "model_dir": MODEL_DIR,
                       "model_sha256": _sha_file(gdir / "model.pt"),
                       "scaler_sha256": _sha_file(gdir / "scaler.json"),
                       "threshold_sha256": _sha_file(gdir / "threshold.json"),
                       "p_thr": p_thr, "p_susp": p_susp, "p_thr_selected_on": th_g.get("selected_on")}
        # TEMPORARY COMPATIBILITY ADAPTER: the decider still indexes a round's predictions by the method's
        # own key, so the single client-level model is published under that key. There is one model and
        # one probability per client; the key is a name, not a variant. It goes when the decision and
        # aggregation steps are rebuilt.
        gobs = ClientInferenceObserver(run_id, tobs, cobs, sobs.rolling, model, scaler, th_g,
                                       variant=spec.gnn)
        hooks.append(gobs)
    elif spec.gnn:
        model, scaler, th_g = models[spec.gnn]
        p_thr, p_susp = th_g["p_thr"], th_g["p_susp"]
        gdir = root / cfg.method.gnn_dir / spec.gnn
        info["gnn"] = {"variant": {"M7": "G7", "M8": "G8"}[spec.gnn], "model_sha256": _sha_file(gdir / "model.pt"),
                       "scaler_sha256": scaler.sha256() if hasattr(scaler, "sha256") else _sha_file(gdir / "scaler.json"),
                       "threshold_sha256": _sha_file(gdir / "threshold.json"), "p_thr": p_thr, "p_susp": p_susp,
                       "p_thr_selected_on": th_g.get("selected_on")}
        gobs = GNNInferenceObserver(run_id, tobs, cobs, cfg.trust.epsilon, {spec.gnn: (model, scaler, th_g)})
        hooks.append(gobs)
    decider = Decider(spec, tobs, cobs, gobs, p_thr, p_susp, cfg.fl.n_samples_cap_factor,
                      cfg.method.aggregation_epsilon, proposed=client_gnn, trust_only=trust_only)
    if trust_only:
        info["aggregation"] = {"rule": "alpha_k = T_k / sum_j T_j", "data_size_weighting": False,
                               "weight_cap": False, "hard_exclusion": False,
                               "degenerate_fallback": "equal weights, participation preserved"}
    elif client_gnn:
        info["aggregation"] = {"rule": "S_k = T_k * (1 - P_k); alpha_k = S_k / sum_j S_j",
                               "data_size_weighting": False, "weight_cap": False,
                               "hard_exclusion": False,
                               "degenerate_fallback": "equal weights, participation preserved"}
    return spec, hooks, decider, (tobs, cobs, gobs), info


def compact_gt(gt: dict) -> dict:
    return {k: gt[k] for k in ("schema_version", "run_id", "wording", "visibility", "attack", "poisoning_mode",
                               "poison_assembly", "group_size_rule", "groups", "clients", "rounds")}


def ledger_rounds(run_id: str, spec_name: str, history: list[dict], decisions: list) -> list[dict]:
    """Per-round record for the P6 ledger: everything the decision used and produced, plus model hashes."""
    out = []
    for h, d in zip(history, decisions):
        upd = {c["client_id"]: c["update_sha256"] for c in h["clients"]}
        out.append({"run_id": run_id, "method": spec_name, "round": d.round, "client_ids": d.order,
                    "global_sha256_before": h["global_sha256_before"], "global_sha256_after": h["global_sha256_after"],
                    "fallback_previous_model": d.fallback, "all_excluded": all(c["excluded"] for c in d.clients),
                    "similarity_threshold": d.similarity_threshold,
                    "coordination_groups": [{k: g[k] for k in ("group_id", "members", "size", "density", "coord_1",
                                                              "coord_2", "coord_3", "coord_4", "coordination_gate",
                                                              "conditions_met", "coordinated", "status")}
                                            for g in d.groups],
                    "eligible": [c["client_id"] for c in d.clients if not c["excluded"]],
                    "excluded": [c["client_id"] for c in d.clients if c["excluded"]],
                    "clients": [{**c, "update_sha256": upd[c["client_id"]]} for c in d.clients]})
    return out


def run_p5(cfg: Config, root: Path, prepared: Prepared, models: dict | None, out_dir: Path | None,
           set_name: str, setting: str = "main") -> dict:
    t0 = time.perf_counter()
    if cfg.run.role not in ("test", "shifted_test"):
        raise ValueError("P5 evaluation runs are test-role runs (test or shifted_test)")
    run_id = f"{safe(cfg.method.name)}_{make_run_id(cfg)}"
    spec, hooks, decider, (tobs, cobs, gobs), info = build_components(cfg, root, prepared, run_id, models)
    runner = ExperimentRunner(cfg, root, prepared, observers=hooks, phase="p5", decider=decider)
    runner.run_id = run_id
    res = runner.run(write=False)
    gt = compact_gt(build_ground_truth(cfg, run_id, runner._plan, runner.bases, prepared.eval_sets,
                                       prepared.eval_files))
    decisions = decider.log
    ledger = ledger_rounds(run_id, spec.name, res.round_history, decisions)
    cl = client_level(decisions, gt, spec)
    rec = record_level(res.metrics, gt)
    coord = None
    if cobs is not None:
        coord = coordination_metrics(cobs.coordination_rounds, gt, evaluate_coordination(gt, cobs.coordination_rounds))
        coord["used_for_exclusion"] = spec.coordination
    gnn = None
    if gobs is not None:
        ids_by_round = [d.order for d in decisions]
        ident = {c["client_id"]: int(c["is_malicious"]) for c in gt["clients"]}
        act = {(r["round"], c["client_id"]): c["active"] for r in gt["rounds"] for c in r["clients"]}
        p = np.array([c["p_malicious"] for d in decisions for c in d.clients])
        y = np.array([ident[c] for ids in ids_by_round for c in ids])
        a = np.array([bool(act[(d.round, c)]) for d in decisions for c in d.order])
        mask = (y == 0) | a
        gnn = {"variant": info["gnn"]["variant"], "p_thr": info["gnn"]["p_thr"],
               "all_rounds": node_metrics(p, y, info["gnn"]["p_thr"]),
               "active_rounds": node_metrics(p[mask], y[mask], info["gnn"]["p_thr"]),
               "constant_prediction_rounds": int(sum(np.ptp([c["p_malicious"] for c in d.clients]) < 1e-9
                                                     for d in decisions))}
    curves = [{"round": h["round"], "global_train_loss": h["global_train_loss"],
               "val_loss": h["validation"]["loss"], "val_accuracy": h["validation"]["accuracy"],
               "test_loss": h["test"]["loss"] if h["test"] else None,
               "test_accuracy": h["test"]["accuracy"] if h["test"] else None} for h in res.round_history]
    seconds = time.perf_counter() - t0
    n_params = int(sum(v.numel() for v in res.final_state.values()))
    meta = {
        "schema_version": cfg.schema_version, "phase": "P5", "run_id": run_id, "set": set_name, "setting": setting,
        "method": spec.name, "method_spec": spec.__dict__, "scenario": cfg.run.scenario, "role": cfg.run.role,
        "num_clients": cfg.fl.num_clients, "partition": cfg.partition.mode, "seed": cfg.seeds.run_seed,
        "attacker_fraction": cfg.attack.attacker_fraction, "reference": cfg.trust.reference,
        "config_hash": config_hash(cfg), "seeds": seed_plan(cfg).as_dict(), "wording": cfg.wording,
        "aggregation": ("FedAvg n_k" if spec.name == "M1" else "rule A: T*n_k" if spec.name == "M2" else
                        "rule C: 1[k in S]*min(n_k, c*median n)*trust*(1-p_k), fallback W(r-1) if sum <= eps"),
        "n_samples_cap_factor": cfg.fl.n_samples_cap_factor, "aggregation_epsilon": cfg.method.aggregation_epsilon,
        "trust_parameters": {"alpha": cfg.trust.alpha, "variance_window": cfg.trust.variance_window,
                             "r_min": cfg.trust.r_min, "reference": cfg.trust.reference},
        "coordination_parameters": {"kappa": cfg.coordination.kappa, "group_log_base": cfg.coordination.group_log_base,
                                    "persistence_window": cfg.coordination.persistence_window},
        **info, "canonical_client_order": hooks[0].order,
        "final_global_model_sha256": ledger[-1]["global_sha256_after"],
        "ground_truth": "ground_truth.json (evaluation only)",
    }
    metrics = {"run_id": run_id, "method": spec.name, "record_level": rec, "client_level": cl,
               "coordination": coord, "gnn": gnn, "curves": curves,
               "cost": {"seconds_total": seconds, "seconds_per_round": seconds / cfg.fl.rounds,
                        "bytes_uplink_per_round": cfg.fl.num_clients * n_params * 4,
                        "fallback_rounds": cl["fallback_rounds"],
                        "note": "seconds are wall-clock and not reproducible"},
               "validation_record_level_final": {k: res.metrics["validation"]["scopes"]["balanced"][k]
                                                 for k in ("f1", "accuracy", "loss")}}
    if out_dir is not None:
        d = out_dir / run_id
        write_json(d / "meta.json", meta)
        write_json(d / "rounds.json", {"schema": LEDGER_SCHEMA, "run_id": run_id, "method": spec.name,
                                       "rounds": ledger})
        write_json(d / "metrics.json", metrics)
        write_json(d / "ground_truth.json", gt)
    return {"meta": meta, "metrics": metrics, "ledger": ledger, "gt": gt, "final_state": res.final_state,
            "decisions": decisions, "observers": (tobs, cobs, gobs)}
