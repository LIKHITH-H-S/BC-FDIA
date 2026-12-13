"""The four-method comparison of the finalized architecture.

    centralized      one MLP trained centrally on the training split
    fedavg           alpha_k = n_k / sum_j n_j
    fedavg_trust     alpha_k = T_k / sum_j T_j                      (Step 1 voltage trust)
    proposed         alpha_k = S_k / sum_j S_j,  S_k = T_k (1 - P_k) (Steps 1-5, the live path)

Every method uses the same 700/150/150 split, the same 15-feature MLP, the same client partition, the
same 30 rounds where applicable, the same attack setup and the same held-out test protocol. The only
difference between the three federated methods is the aggregation rule; `proposed` runs the real live
path rather than a re-implementation of its formula.

Held-out test records take no part in training, trust, the graph, the GNN, threshold selection or
feature scaling. They are scored once, at the end, by `evaluate_eval_set`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import Config, load_config
from ..eval.record_level import evaluate_eval_set
from hashlib import sha256
from ..fl.model import build_model, configure_determinism, flatten, state_sha256
from ..gnn.train import node_metrics
from ..io.writer import write_json
from ..seeding import rng, seed_plan
from ..similarity import SimilarityObserver
from .p0 import prepare
from .p4 import _cfg, _labels, calibration_files
from .p5 import build_components

OUT_DIR = "results/p17/four_methods"


def test_set_digest(eval_set) -> str:
    """SHA-256 over the held-out test records, so four methods can be proved to share one test set.

    Covers the record ids, the labels, the attack primitive and every feature value, in a fixed column
    order, at full float precision.
    """
    df = eval_set.records.sort_values("record_id").reset_index(drop=True)
    return sha256(df.to_csv(index=False, float_format="%.17g").encode()).hexdigest()
#: Calibration for this work lives outside the frozen results/calibration/ tree.
CALIBRATION_SUBDIR = "p17/calibration"

#: The four methods, their identifiers and their exact aggregation rule. `method.name` is the pipeline
#: method whose components the federated runs assemble; the aggregation rule is what distinguishes them.
METHODS = {
    "centralized": {"label": "Centralized MLP", "federated": False, "rule": "no aggregation (one model)"},
    "fedavg": {"label": "Standard FedAvg", "federated": True, "pipeline_method": "M1",
               "rule": "alpha_k = n_k / sum_j n_j"},
    "fedavg_trust": {"label": "FedAvg + Trust", "federated": True, "pipeline_method": "M2",
                     "rule": "alpha_k = T_k / sum_j T_j"},
    "proposed": {"label": "Full Proposed", "federated": True, "pipeline_method": "M8",
                 "rule": "S_k = T_k (1 - P_k); alpha_k = S_k / sum_j S_j"},
}


# ---------------------------------------------------------------------------- A. centralized MLP
def train_centralized(cfg: Config, root: Path, prepared, epochs: int | None = None) -> dict:
    """Train the same 15 -> 32 -> 16 -> 1 MLP centrally on the pooled training data.

    Same data definition as the federation: the central trainer receives exactly the records the clients
    hold between them in a round -- their shares of the 700 training records, the labelled FDIA example
    records the pipeline gives every client, and, in an attacked scenario, the attacking client's
    injected records. That is what "centralized" means here: one party holding everyone's data, with no
    defence. Pooling the clients' own datasets rather than re-deriving them keeps the two arms on the
    same data by construction.

    The federated methods see 30 rounds x 2 local epochs, so the centralized model is given the same
    epoch budget. Early stopping watches the validation split only; the test split is never read.
    """
    configure_determinism(cfg.fl.torch_threads)
    seeds = seed_plan(cfg)
    feats = prepared.unique.feature_columns
    budget = epochs if epochs is not None else cfg.fl.rounds * cfg.fl.local_epochs

    from ..fl.runner import ExperimentRunner
    assembler = ExperimentRunner(cfg, root, prepared, observers=[], phase="p3")
    parts = [assembler.client_round_data(cid, 1) for cid in sorted(assembler.bases)]
    Xs = torch.from_numpy(np.concatenate([d.X for d in parts]))
    y = torch.from_numpy(np.concatenate([d.y for d in parts]).astype(np.float32))

    model = build_model(len(feats), cfg.fl.hidden_layers, seeds.init)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.fl.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    g = rng(seeds.train, 17)
    best, best_state, curve = float("inf"), None, []
    for epoch in range(budget):
        model.train()
        order = g.permutation(len(Xs))
        total = 0.0
        for s0 in range(0, len(order), cfg.fl.batch_size):
            b = torch.from_numpy(order[s0:s0 + cfg.fl.batch_size].copy())
            opt.zero_grad()
            loss = loss_fn(model(Xs[b]), y[b])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        val = evaluate_eval_set(model, prepared.eval_sets["val"], prepared.ranges, feats,
                                cfg.evaluation.decision_threshold)["scopes"]["balanced"]
        curve.append({"epoch": epoch + 1, "train_loss": total / len(Xs),
                      "validation": {"loss": val["loss"], "accuracy": val["accuracy"]}})
        if val["loss"] < best - 1e-12:
            best, best_state = val["loss"], {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "curve": curve, "epochs": budget, "training_records": int(len(y)),
            "attacker_ids": sorted(assembler._plan.attackers) if getattr(assembler, "_plan", None) else [],
            "training_positives": int(y.sum()),
            "selected_on": "validation split (balanced scope); the test split is not read",
            "global_sha256": state_sha256(model.state_dict())}


# ---------------------------------------------------------------------------- B-D. federated methods
def run_federated(name: str, root: Path, base: Config, scenario: str, seed: int, partition: str,
                  fraction: float | None, num_clients: int | None = None,
                  overrides: dict | None = None) -> dict:
    """One federated method, end to end, under the shared protocol. Returns its model and its records."""
    spec = METHODS[name]
    # Trust and coordination thresholds are calibrated per client count and partition on honest-only
    # data, so the lookup must use this run's client count, not the configuration default. Missing
    # combinations are calibrated on first use by the project's own routine.
    base_k = base if num_clients is None else base.model_copy(deep=True)
    if num_clients is not None:
        base_k.fl.num_clients = int(num_clients)
        # The calibration routine rebuilds a Config from this base, so an admitted client count outside
        # the project's list has to be carried here too, not only into the run's own configuration.
        allowed = (overrides or {}).get("partition.allowed_num_clients")
        if allowed is not None:
            base_k.partition.allowed_num_clients = list(allowed)
    # Calibrated into the matrix's own directory, so nothing is added inside the frozen results tree.
    tf, cf = calibration_files(root, base_k, partition, "p4", subdir=CALIBRATION_SUBDIR)
    ov = {"trust.calibration_file": tf, "coordination.calibration_file": cf,
          "method.name": spec["pipeline_method"], **(overrides or {})}
    if num_clients is not None:
        ov["fl.num_clients"] = int(num_clients)
    cfg = _cfg(root, base, scenario, seed, "test", partition, fraction, ov)
    prepared = prepare(cfg, root, write=False)
    run_id = f"EVAL4_{name}_s{seed}"

    if name == "fedavg":
        # Standard FedAvg: the runner's own sample-weighted aggregation, with no decider at all, so no
        # trust, graph, GNN or exclusion can touch it.
        hooks, decider = [], None
        from ..fl.runner import ExperimentRunner
        runner = ExperimentRunner(cfg, root, prepared, observers=hooks, phase="p3", decider=decider)
    else:
        voltage = True
        rolling = name == "proposed"
        _, hooks, decider, (tobs, cobs, gobs), info = build_components(
            cfg, root, prepared, run_id, None, voltage_trust=voltage, rolling_similarity=rolling,
            client_gnn=rolling, trust_only=(name == "fedavg_trust"))
        from ..fl.runner import ExperimentRunner
        runner = ExperimentRunner(cfg, root, prepared, observers=hooks, phase="p3", decider=decider)

    result = runner.run(write=False)
    # Ground truth, read after the run for the record only. It never reaches a feature, the graph, a
    # threshold or an aggregation weight.
    attackers = sorted(getattr(runner, "_plan", None).attackers) if getattr(runner, "_plan", None) else []
    feats = prepared.unique.feature_columns
    # the finished global model, rebuilt from the run's own final state
    final = build_model(len(feats), cfg.fl.hidden_layers, seed_plan(cfg).init)
    final.load_state_dict(result.final_state)
    final.eval()
    out = {
        "method": name, "label": spec["label"], "rule": spec["rule"], "run_id": run_id,
        "pipeline_method": spec.get("pipeline_method"),
        "seed": seed, "scenario": scenario, "partition": partition, "fraction": fraction,
        "client_count": cfg.fl.num_clients,
        "rounds": [{"round": h["round"], "method": name,
                    "validation": h["validation"], "global_sha256": h["global_sha256_after"],
                    "aggregation": h["aggregation"]} for h in result.round_history],
        "global_sha256": result.round_history[-1]["global_sha256_after"],
        "test": evaluate_eval_set(final, prepared.eval_sets["test"], prepared.ranges,
                                  feats, cfg.evaluation.decision_threshold),
        "test_set_sha256": test_set_digest(prepared.eval_sets["test"]),
        "attacker_ids": attackers, "attacker_count": len(attackers),
        "ledger": None,
        "ledger_note": "no ledger is built for a matrix run; the tamper-evidence demonstration is a "
                       "separate exercise and is not an ML metric",
        "weights_last_round": ({r["client_id"]: r.get("alpha_k", r.get("weight"))
                                for r in decider.log[-1].clients} if decider else
                               {c["client_id"]: c["aggregation_weight"]
                                for c in result.round_history[-1]["clients"]}),
    }
    if name == "proposed":
        out["gnn_client_level"] = gnn_client_metrics(runner, gobs, decider)
        # Per-client detail of the final round, so the dashboard can later show trust, the malicious
        # probability, S_k, alpha_k and the dynamic graph edges for a representative run.
        last = decider.log[-1]
        out["clients_last_round"] = [{k: r.get(k) for k in ("client_id", "T", "p_malicious", "S_k",
                                                            "alpha_k", "n_k", "status")}
                                     for r in last.clients]
        graph = cobs.graphs[-1]
        out["graph_last_round"] = {"round": graph["round"], "similarity_source": graph["similarity_source"],
                                   "min_similarity": graph["min_similarity"], "top_k": graph["top_k"],
                                   "edges": graph["edges"], "degree": graph["degree"]}
        # Every round's internals, which is what a 30-round view of trust, P(malicious), S_k, alpha_k
        # and the graph needs. Scalars and edge lists only; no model state.
        out["client_rounds"] = [
            {"round": d.round,
             "clients": [{k: r.get(k) for k in ("client_id", "T", "p_malicious", "S_k", "alpha_k")}
                         for r in d.clients]}
            for d in decider.log]
        out["graph_rounds"] = [
            {"round": g["round"], "edges": g["edges"], "degree": g["degree"],
             "top_k": g["top_k"], "min_similarity": g["min_similarity"]}
            for g in cobs.graphs]
    return out


def gnn_client_metrics(runner, gobs, decider) -> dict:
    """Client-level GNN metrics against the controlled attacker/honest labels.

    Evaluation only: the labels are read here, after the run, and never reached a feature, the graph or
    an aggregation weight. These are client-level figures and are never reported as record-level FDIA
    detection metrics.
    """
    plan = runner._plan
    p, y = [], []
    for rec in gobs.predictions:
        for cid, v in rec["clients"].items():
            p.append(float(next(iter(v.values()))["p_malicious"]))
            y.append(_labels(plan, cid, rec["round"])[0])
    p, y = np.asarray(p), np.asarray(y)
    m = node_metrics(p, y, gobs.th["p_thr"])
    return {"level": "client", "unit": "client-round", "p_thr": gobs.th["p_thr"],
            "accuracy": (m["confusion"]["tp"] + m["confusion"]["tn"]) / max(1, len(y)),
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "confusion": m["confusion"], "nodes": int(len(y)), "attackers": int(y.sum()),
            "note": "client-level only; not a record-level FDIA detection metric"}


# ---------------------------------------------------------------------------- the comparison
def compare(root: Path, scenario: str = "A_single", seed: int = 100, partition: str = "iid",
            fraction: float | None = None, num_clients: int | None = None,
            write: bool = True, overrides: dict | None = None) -> dict:
    base = load_config(root / "config/default.yaml")
    ov = dict(overrides or {})
    if num_clients is not None:
        ov["fl.num_clients"] = int(num_clients)
    cfg = _cfg(root, base, scenario, seed, "test", partition, fraction, ov)
    prepared = prepare(cfg, root, write=False)
    feats = prepared.unique.feature_columns

    central = train_centralized(cfg, root, prepared)
    results = {"centralized": {
        "method": "centralized", "label": METHODS["centralized"]["label"],
        "rule": METHODS["centralized"]["rule"], "federated": False, "method": "centralized",
        "epochs": central["epochs"], "selected_on": central["selected_on"],
        "training_records": central["training_records"], "training_positives": central["training_positives"],
        "global_sha256": central["global_sha256"],
        "rounds": [{"round": c["epoch"], "method": "centralized", "validation": c["validation"],
                    "global_sha256": None, "aggregation": "none"} for c in central["curve"]],
        "test": evaluate_eval_set(central["model"], prepared.eval_sets["test"], prepared.ranges, feats,
                                  cfg.evaluation.decision_threshold),
        "test_set_sha256": test_set_digest(prepared.eval_sets["test"]),
        "attacker_ids": central["attacker_ids"], "attacker_count": len(central["attacker_ids"]),
        "ledger": None,
        "ledger_note": "no ledger is built for a matrix run"}}
    for name in ("fedavg", "fedavg_trust", "proposed"):
        results[name] = run_federated(name, root, base, scenario, seed, partition, fraction, num_clients,
                                      overrides=overrides)

    doc = {
        "kind": "four-method comparison",
        "protocol": {"records": 1000, "train": 700, "validation": 150, "test": 150,
                     "model": "MLP 15 -> 32 -> 16 -> 1", "rounds": base.fl.rounds,
                     "clients": cfg.fl.num_clients, "partition": partition, "scenario": scenario,
                     "attacker_fraction": fraction, "seed": seed,
                     "decision_threshold": base.evaluation.decision_threshold,
                     "test_used_for": "final scoring only"},
        "methods": {k: METHODS[k] for k in METHODS},
        "results": results,
    }
    if write:
        write_json(root / OUT_DIR / "comparison.json", doc)
    return doc
