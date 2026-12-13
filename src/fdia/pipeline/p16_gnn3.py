"""Training of the finalized architecture's 3-feature client-level GNN.

The earlier model was trained on twelve features and is therefore incompatible with this one; its
checkpoint is never loaded here. This module collects fresh training graphs through the finalized
pipeline (voltage trust, rolling similarity, dynamic graph), fits a scaler on the training split only,
trains, selects the probability threshold on the validation split only, and writes the result to its
own directory. Nothing under results/p4 is read or written.

Labels enter in exactly one place: `_labels` attaches the controlled attacker/honest status to each
node AFTER the round has been observed, as the supervised target. No label is ever a feature.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..config import Config, load_config
from ..gnn.client_features import FEATURES, NUM_FEATURES
from ..gnn.client_observer import ClientFeatureObserver
from ..fl.model import configure_determinism
from ..gnn.model import ClientGCN
from ..gnn.scaler import FeatureScaler
from ..gnn.train import node_metrics, predict, select_threshold, train_gnn
from ..io.writer import write_json
from ..seeding import seed_plan
from ..similarity import SimilarityObserver, WINDOW
from .p0 import prepare
from .p4 import _cfg, _labels, calibration_files, jobs
from .p5 import build_components

#: Where the 3-feature model lives. Deliberately not results/p4/gnn: that holds the frozen 12-feature
#: model, which this one must never overwrite or be confused with.
MODEL_DIR = "results/p16/gnn3"
VARIANT = "proposed"


def _prepared_cache(root: Path):
    """`prepare` re-reads and re-splits the dataset on every call, which dominates the run time when
    hundreds of jobs share the same data. It depends only on the dataset, split, scaling, examples and
    eval-set settings, none of which vary across these jobs, so it is computed once per distinct key."""
    cache: dict = {}

    def get(cfg: Config):
        key = json.dumps([cfg.dataset.model_dump(mode="json"), cfg.split.model_dump(mode="json"),
                          cfg.scaling.model_dump(mode="json"), cfg.examples.model_dump(mode="json"),
                          cfg.eval_sets.model_dump(mode="json"), cfg.seeds.model_dump(mode="json"),
                          cfg.wording], sort_keys=True)
        if key not in cache:
            cache[key] = prepare(cfg, root, write=False)
        return cache[key]
    return get


def collect(root: Path, base: Config, split: str, limit: int | None = None, prepared_for=None) -> list[dict]:
    """Run the split's jobs through the finalized pipeline and return labelled graph samples."""
    out = []
    prepared_for = prepared_for or _prepared_cache(root)
    todo = jobs(base, split)[:limit]
    for n, job in enumerate(todo, 1):
        tf, cf = calibration_files(root, base, job["partition"], "p4")
        # The seed ranges already separate the splits (train 0-29, val 30-39); the run role names the
        # seed role the project reserves, so validation graphs use the "validation" role.
        role = {"train": "gnn_train", "val": "validation"}[split]
        cfg = _cfg(root, base, job["scenario"], job["seed"], role, job["partition"],
                   job["fraction"], {"trust.calibration_file": tf, "coordination.calibration_file": cf,
                                     "method.name": "M6"})
        prepared = prepared_for(cfg)
        rid = f"GNN3_{split}_{job['scenario']}_{job['partition']}_s{job['seed']}_f{job['fraction']}"
        spec, hooks, decider, (tobs, cobs, _), _ = build_components(
            cfg, root, prepared, rid, None, voltage_trust=True, rolling_similarity=True)
        sobs = next(h for h in hooks if isinstance(h, SimilarityObserver))
        fobs = ClientFeatureObserver(rid, tobs, cobs, sobs.rolling)
        hooks.append(fobs)                       # after trust, similarity and the graph
        from ..fl.runner import ExperimentRunner
        runner = ExperimentRunner(cfg, root, prepared, observers=hooks, phase="p3", decider=decider)
        runner.run(write=False)
        plan = runner._plan                      # targets only, attached after the run
        for s in fobs.samples:
            y, act = zip(*[_labels(plan, c, s["round"]) for c in s["client_ids"]])
            out.append({**s, "y": np.array(y), "active": np.array(act), "run_id": rid, **job})
        if n % 25 == 0:
            print(f"  {split}: {n}/{len(todo)} runs", flush=True)
    return out


def train(root: Path, base: Config, train_s: list[dict], val_s: list[dict], out_dir: Path) -> dict:
    configure_determinism(1)
    g, seeds = base.gnn, seed_plan(base)
    prov = {"features": list(FEATURES), "train_graphs": len(train_s), "val_graphs": len(val_s),
            "train_seeds": g.train_seeds, "val_seeds": g.val_seeds,
            "fitted_on": "training graphs only; no validation or test data"}
    # variant=None: the 3-feature matrix is already exactly the model's input, with no variant masking.
    model, scaler, curve, stats = train_gnn(train_s, val_s, None, g, seeds.gnn, prov,
                                            in_features=NUM_FEATURES)
    # The threshold is chosen on the validation split only, under the same false-positive budget.
    pv = np.concatenate(predict(model, val_s, None, scaler))
    yv = np.concatenate([s["y"] for s in val_s])
    th = select_threshold(pv, yv, g.p_thr_max_fpr)
    th["p_susp"] = g.p_susp
    th["selected_on"] = {"split": "val", "seeds": g.val_seeds, "graphs": len(val_s),
                         "max_fpr": g.p_thr_max_fpr}
    hist = {"curve": curve, **stats, "validation_metrics": node_metrics(pv, yv, th["p_thr"])}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    write_json(out_dir / "config.json", {
        "architecture": "2-layer edge-weighted GCN", "in_features": NUM_FEATURES,
        "features": list(FEATURES), "hidden": g.hidden, "dropout": g.dropout, "classes": 2,
        "similarity_window": WINDOW,
        "incompatible_with": "results/p4/gnn (12-feature model); checkpoints are not interchangeable"})
    write_json(out_dir / "scaler.json", scaler.to_json())
    write_json(out_dir / "threshold.json", th)
    write_json(out_dir / "training.json", {"features": list(FEATURES), **hist})
    return {"model": model, "scaler": scaler, "threshold": th, "history": hist}


def load_model(d: Path) -> tuple[ClientGCN, FeatureScaler, dict]:
    """Load the 3-feature model, refusing anything whose shape says it is the old 12-feature one."""
    cfgd = json.loads((d / "config.json").read_text())
    if int(cfgd.get("in_features", 0)) != NUM_FEATURES:
        raise ValueError(f"{d} declares {cfgd.get('in_features')} input features; the client-level GNN "
                         f"takes {NUM_FEATURES}")
    state = torch.load(d / "model.pt")
    first = state["conv1.lin.weight"]
    if first.shape[1] != NUM_FEATURES:
        raise ValueError(f"checkpoint at {d} was trained on {first.shape[1]} features and cannot be "
                         f"loaded into the {NUM_FEATURES}-feature client GNN")
    m = ClientGCN(NUM_FEATURES, cfgd["hidden"], 2, cfgd["dropout"])
    m.load_state_dict(state)
    m.eval()
    return m, FeatureScaler.from_json(json.loads((d / "scaler.json").read_text())), \
        json.loads((d / "threshold.json").read_text())


def main(root: Path, limit: int | None = None) -> dict:
    base = load_config(root / "config/default.yaml")
    cache = _prepared_cache(root)
    print("collecting training graphs", flush=True)
    tr = collect(root, base, "train", limit, cache)
    print(f"collected {len(tr)} training graphs", flush=True)
    va = collect(root, base, "val", None if limit is None else max(1, limit // 3), cache)
    print(f"collected {len(va)} validation graphs", flush=True)
    res = train(root, base, tr, va, root / MODEL_DIR)
    print(json.dumps({"train_graphs": len(tr), "val_graphs": len(va),
                      "p_thr": res["threshold"]["p_thr"]}, indent=1), flush=True)
    return res
