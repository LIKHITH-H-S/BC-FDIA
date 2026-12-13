"""Phase P4 orchestration: graph datasets, offline GCN training (M7, M8), validation threshold, test inference.

Splits by simulation seed (never mixed):  train = gnn.train_seeds (0-29, role gnn_train)
                                          validation = gnn.val_seeds (30-39, role validation)
                                          test = gnn.test_seeds (100-104, role test)
                                          shifted test = gnn.shifted_test_seeds (105-109, role shifted_test)
Graphs come from runs with trust (M5) and coordination (M6) on and no GNN, so coordination features never depend
on a GNN. Ground truth gives only the node targets (identity) and the active-round flag, after each run.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from ..attacks.plan import AttackPlan
from ..config import Config, config_hash, load_config
from ..coordination.observer import CoordinationObserver
from ..fl.model import configure_determinism
from ..fl.runner import ExperimentRunner
from ..gnn.features import FEATURES
from ..gnn.model import ClientGCN
from ..gnn.observer import GNNFeatureObserver, GNNInferenceObserver
from ..gnn.scaler import FeatureScaler
from ..gnn.train import node_metrics, predict, select_threshold, train_gnn
from ..io.writer import write_json
from ..seeding import seed_plan
from ..trust.observer import TrustObserver
from ..trust.thresholds import load_thresholds
from .p0 import make_run_id, prepare
from .p2 import run_calibration
from .p3 import load_coordination_thresholds, run_coordination_calibration

ROLE = {"train": "gnn_train", "val": "validation", "test": "test", "shifted": "shifted_test"}


def calibration_files(root: Path, base: Config, partition: str, tag: str,
                      subdir: str = "calibration") -> tuple[str, str]:
    """Paths to the trust and coordination calibration for this client count and partition.

    `subdir` exists so that work added after the frozen P0-P7 baseline can calibrate into its own
    directory: `results/calibration/` is covered by the frozen manifest, and a newly generated file
    there would be an addition inside a frozen path. Callers that reproduce a stored phase leave it at
    the default; the four-method matrix passes its own.
    """
    out = root / base.run.output_dir / subdir
    t, c = out / f"K{base.fl.num_clients}_{partition}_{tag}.json", out / f"coordination_K{base.fl.num_clients}_{partition}_{tag}.json"
    if not t.exists() or not c.exists():
        # `_cfg` rebuilds from the configuration file, which carries its own list of supported client
        # counts. A caller that admits a count outside that list must have it admitted here too, or the
        # calibration for that count cannot be built.
        allowed = {"partition.allowed_num_clients": list(base.partition.allowed_num_clients)}
        cfg = _cfg(root, base, "clean", 200, "calibration", partition, None, dict(allowed))
        prepared = prepare(cfg, root, write=False)
        if not t.exists():
            run_calibration(cfg, root, prepared, tag, subdir=subdir)
        cc = _cfg(root, base, "clean", 200, "calibration", partition, None,
                  {**allowed, "trust.calibration_file": str(t.relative_to(root))})
        if not c.exists():
            run_coordination_calibration(cc, root, prepared, tag, subdir=subdir)
    return str(t.relative_to(root)), str(c.relative_to(root))


def _cfg(root: Path, base: Config, scenario: str, seed: int, role: str, partition: str, fraction, extra: dict) -> Config:
    ov = {"run.scenario": scenario, "seeds.run_seed": seed, "run.role": role, "partition.mode": partition,
          "fl.num_clients": base.fl.num_clients, "fl.rounds": base.fl.rounds,
          "fl.save_updates": False, "fl.save_global_models": False, "run.output_dir": base.run.output_dir}
    if fraction is not None:
        ov["attack.attacker_fraction"] = fraction
    ov.update(extra)
    overlays = [root / "config/scenarios" / f"{scenario}.yaml"]
    if role == "shifted_test":
        overlays.append(root / "config/scenarios/shifted.yaml")
    return load_config(root / "config/default.yaml", overlays, ov)


def jobs(base: Config, split: str) -> list[dict]:
    g = base.gnn
    seeds = {"train": g.train_seeds, "val": g.val_seeds, "test": g.test_seeds, "shifted": g.shifted_test_seeds}[split]
    out = []
    for i, seed in enumerate(seeds):
        parts = g.partitions if split in ("test", "shifted") else [g.partitions[i % len(g.partitions)]]
        for part in parts:
            for sc in g.scenarios_fixed:
                out.append({"split": split, "scenario": sc, "fraction": None, "partition": part, "seed": seed})
            for sc in g.scenarios_swept:
                fracs = [None] if split == "shifted" else g.fractions
                for f in fracs:
                    out.append({"split": split, "scenario": sc, "fraction": f, "partition": part, "seed": seed})
    return out


def _labels(plan: AttackPlan, cid: str, r: int) -> tuple[int, bool]:
    return int(plan.is_malicious(cid)), bool(plan.is_active(cid, r))


def run_job(args: tuple) -> list[dict]:
    """Executed in a worker: one simulation -> its graph samples (with targets attached after the run)."""
    root, base_json, job, cal, models_dir = args
    root = Path(root)
    base = Config.model_validate(base_json)
    tfile, cfile = cal[job["partition"]]
    cfg = _cfg(root, base, job["scenario"], job["seed"], ROLE[job["split"]], job["partition"], job["fraction"],
               {"trust.calibration_file": tfile, "coordination.calibration_file": cfile})
    prepared = prepare(cfg, root, write=False)
    th = load_thresholds(root / tfile, cfg)
    theta, pi, src, sha = load_coordination_thresholds(cfg, root)
    rid = f"P4_{make_run_id(cfg)}"
    tobs = TrustObserver(rid, cfg.trust, th)
    cobs = CoordinationObserver(rid, cfg.coordination, cfg.fl.num_clients, seed_plan(cfg).coordination, theta, pi,
                                tobs, src, sha)
    if models_dir:
        gobs = GNNInferenceObserver(rid, tobs, cobs, cfg.trust.epsilon, load_models(Path(models_dir)))
    else:
        gobs = GNNFeatureObserver(rid, tobs, cobs, cfg.trust.epsilon)
    runner = ExperimentRunner(cfg, root, prepared, observers=[tobs, cobs, gobs], phase="p3")
    runner.run(write=False)
    plan = runner._plan                                         # targets only, attached after the run
    samples = []
    for s in gobs.samples:
        y, act = zip(*[_labels(plan, c, s["round"]) for c in s["client_ids"]])
        samples.append({**s, "y": np.array(y), "active": np.array(act), "run_id": rid, **job})
    if models_dir:
        out = root / base.run.output_dir / "p4/runs" / rid
        gobs.write(out)
        pred = {v: np.concatenate([[r["clients"][c][v]["p_malicious"] for c in s["client_ids"]]
                                   for r, s in zip(gobs.predictions, gobs.samples)]) for v in gobs.models}
        y_all = np.concatenate([s["y"] for s in samples])
        act_all = np.concatenate([s["active"] for s in samples])
        mask = (y_all == 0) | act_all
        write_json(out / "gnn_metrics.json", {"run_id": rid, "job": job, "note": "P4 component validation; not final M1-M8 results",
                                               **{v: {"all_rounds": node_metrics(p, y_all, gobs.models[v][2]["p_thr"]),
                                                      "active_rounds": node_metrics(p[mask], y_all[mask], gobs.models[v][2]["p_thr"])}
                                                  for v, p in pred.items()}})
        for s, r in zip(samples, gobs.predictions):
            s["p"] = {v: np.array([r["clients"][c][v]["p_malicious"] for c in s["client_ids"]]) for v in gobs.models}
    return samples


def build_split(root: Path, base: Config, split: str, cal: dict, models_dir: str | None = None) -> list[dict]:
    args = [(str(root), base.model_dump(mode="json"), j, cal, models_dir) for j in jobs(base, split)]
    if base.gnn.workers > 1:
        with mp.get_context("fork").Pool(base.gnn.workers) as pool:
            results = pool.map(run_job, args, chunksize=1)
    else:
        results = [run_job(a) for a in args]
    return [s for res in results for s in res]


def save_samples(path: Path, samples: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_models(d: Path) -> dict:
    out = {}
    for v in ("M7", "M8"):
        cfgd = json.loads((d / v / "config.json").read_text())
        m = ClientGCN(12, cfgd["hidden"], 2, cfgd["dropout"])
        m.load_state_dict(torch.load(d / v / "model.pt"))
        m.eval()
        out[v] = (m, FeatureScaler.from_json(json.loads((d / v / "scaler.json").read_text())),
                  json.loads((d / v / "threshold.json").read_text()))
    return out


def train_variants(root: Path, base: Config, train_s: list[dict], val_s: list[dict], out: Path, data_sha: dict) -> dict:
    configure_determinism(1)
    g = base.gnn
    seeds = seed_plan(base)
    res = {}
    for v in ("M7", "M8"):
        prov = {"train_seeds": g.train_seeds, "val_seeds": g.val_seeds, "train_graphs": len(train_s),
                "train_data_sha256": data_sha["train"]}
        model, scaler, curve, info = train_gnn(train_s, val_s, v, g, seeds.gnn, prov)
        pv = np.concatenate(predict(model, val_s, v, scaler))
        yv = np.concatenate([s["y"] for s in val_s])
        th = select_threshold(pv, yv, g.p_thr_max_fpr)
        th.update(p_susp=g.p_susp, selected_on="validation seeds only", max_fpr=g.p_thr_max_fpr)
        d = out / v
        d.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), d / "model.pt")
        write_json(d / "scaler.json", scaler.to_json())
        write_json(d / "config.json", {"variant": v, "architecture": "2-layer edge-weighted GCN (PyG GCNConv), self-loops, "
                                       "ReLU, dropout, softmax; p_k = Z[k,1]", "in_features": 12, "features": FEATURES,
                                       "coordination_features": "zeroed" if v == "M7" else "P3 client indicators",
                                       "hidden": g.hidden, "classes": 2, "dropout": g.dropout, "lr": g.lr,
                                       "weight_decay": g.weight_decay, "max_epochs": g.max_epochs, "patience": g.patience,
                                       "batch_graphs": g.batch_graphs, "gnn_seed": seeds.gnn,
                                       "train_seeds": g.train_seeds, "val_seeds": g.val_seeds,
                                       "config_hash": config_hash(base), "data_sha256": data_sha, **info})
        write_json(d / "training_curve.json", {"variant": v, "curve": curve})
        write_json(d / "threshold.json", th)
        mask = (yv == 0) | np.concatenate([s["active"] for s in val_s])
        write_json(d / "validation_metrics.json", {"variant": v, "split": "validation", "seeds": g.val_seeds,
                                                   "all_rounds": node_metrics(pv, yv, th["p_thr"]),
                                                   "active_rounds": node_metrics(pv[mask], yv[mask], th["p_thr"])})
        res[v] = {"threshold": th, "info": info}
    return res
