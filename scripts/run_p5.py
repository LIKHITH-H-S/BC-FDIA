"""P5: calibrations, then the paired M1-M8 matrix (main, shifted, scale, majority, loo, sensitivity).

Usage: PYTHONPATH=src python scripts/run_p5.py --stage calibrate|main|shifted|scale|majority|loo|sensitivity|all
Resumable: finished runs are listed in results/p5/index/<set>.jsonl and skipped.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdia.pipeline.p4 import load_models                         # noqa: E402
from fdia.pipeline.p5_matrix import cal_key, cal_overrides, jobs, run_set   # noqa: E402

SETS = ["main", "shifted", "scale", "majority", "loo", "sensitivity"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def calibrate_all():
    keys = sorted({cal_key(j) for s in SETS for j in jobs(s)}, key=str)
    for k in keys:
        t = time.time()
        ov = cal_overrides(ROOT, *k)
        log(f"calibration {k}: {time.time()-t:.0f}s -> " + ", ".join(f"{a}={b}" for a, b in ov.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    stages = ["calibrate"] + SETS if a.stage == "all" else a.stage.split(",")
    models = load_models(ROOT / "results/p4/gnn")
    for st in stages:
        if st == "calibrate":
            calibrate_all()
        else:
            run_set(ROOT, st, models, a.workers, log)
    log("done")
