"""P4: calibrations (K=10, both partitions), graph datasets, GCN training (M7, M8), test inference + evaluation.

Usage:  PYTHONPATH=src python scripts/run_p4.py [--stage all|data|train|test]
P4 COMPONENT VALIDATION — NOT FINAL M1–M8 EXPERIMENT RESULTS.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdia.config import load_config                                   # noqa: E402
from fdia.gnn.train import node_metrics                               # noqa: E402
from fdia.io.writer import write_json                                 # noqa: E402
from fdia.pipeline.p4 import build_split, calibration_files, save_samples, train_variants  # noqa: E402

OUT = ROOT / "results/p4"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "data", "train", "test"])
    a = ap.parse_args()
    base = load_config(ROOT / "config/default.yaml")
    cal = {p: calibration_files(ROOT, base, p, "p4") for p in base.gnn.partitions}
    log(f"calibrations: {cal}")
    sha = {}
    if a.stage in ("all", "data"):
        for split in ("train", "val"):
            t = time.time()
            s = build_split(ROOT, base, split, cal)
            sha[split] = save_samples(OUT / f"data/{split}.pt", s)
            log(f"{split}: {len(s)} graphs from {len({x['run_id'] for x in s})} runs in {time.time()-t:.0f}s")
        write_json(OUT / "data/manifest.json", {"sha256": sha, "seeds": {"train": base.gnn.train_seeds, "val": base.gnn.val_seeds}})
    if a.stage in ("all", "train"):
        sha = json.loads((OUT / "data/manifest.json").read_text())["sha256"]
        tr, va = torch.load(OUT / "data/train.pt", weights_only=False), torch.load(OUT / "data/val.pt", weights_only=False)
        t = time.time()
        res = train_variants(ROOT, base, tr, va, OUT / "gnn", sha)
        log(f"trained in {time.time()-t:.0f}s: " + json.dumps({v: {k: r['threshold'][k] for k in ('p_thr', 'f1', 'fpr')} | {'epochs': r['info']['epochs_run']} for v, r in res.items()}))
    if a.stage in ("all", "test"):
        summary = {"label": "P4 COMPONENT VALIDATION — NOT FINAL M1–M8 EXPERIMENT RESULTS"}
        for split in ("test", "shifted"):
            t = time.time()
            s = build_split(ROOT, base, split, cal, str(OUT / "gnn"))
            save_samples(OUT / f"data/{split}_with_predictions.pt", s)
            log(f"{split}: {len(s)} graphs in {time.time()-t:.0f}s")
            summary[split] = evaluate(s, OUT / "gnn")
        write_json(OUT / "test_summary.json", summary)


def evaluate(samples, gdir) -> dict:
    th = {v: json.loads((gdir / v / "threshold.json").read_text())["p_thr"] for v in ("M7", "M8")}
    out = {}
    groups = {"overall": lambda s: True}
    for sc in sorted({s["scenario"] for s in samples}):
        groups[sc] = (lambda sc: lambda s: s["scenario"] == sc)(sc)
        for f in sorted({s["fraction"] for s in samples if s["scenario"] == sc and s["fraction"] is not None}):
            groups[f"{sc}@{f}"] = (lambda sc, f: lambda s: s["scenario"] == sc and s["fraction"] == f)(sc, f)
    for p in ("iid", "non_iid"):
        groups[f"partition={p}"] = (lambda p: lambda s: s["partition"] == p)(p)
    for name, sel in groups.items():
        ss = [s for s in samples if sel(s)]
        if not ss:
            continue
        y = np.concatenate([s["y"] for s in ss]); act = np.concatenate([s["active"] for s in ss])
        mask = (y == 0) | act
        out[name] = {}
        for v in ("M7", "M8"):
            p = np.concatenate([s["p"][v] for s in ss])
            const_graphs = sum(1 for s in ss if np.ptp(s["p"][v]) < 1e-9)
            out[name][v] = {"all_rounds": node_metrics(p, y, th[v]), "active_rounds": node_metrics(p[mask], y[mask], th[v]),
                            "graphs": len(ss), "graphs_with_constant_p": const_graphs, "p_std": float(p.std())}
        x8 = np.vstack([s["x"] for s in ss])
        out[name]["coordination_feature_nonzero_rate"] = {f"coord_{i+1}": float((x8[:, 8 + i] != 0).mean()) for i in range(4)}
        out[name]["m7_m8_prediction_max_abs_diff"] = float(max(np.abs(s["p"]["M7"] - s["p"]["M8"]).max() for s in ss))
    return out


if __name__ == "__main__":
    main()
