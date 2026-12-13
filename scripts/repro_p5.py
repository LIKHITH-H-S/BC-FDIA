"""P5 reproducibility audit: re-run a sample of completed matrix runs from scratch and compare every output.

Sample: per run set, one run per (method, scenario) for the first seed and first partition present (all methods
and scenarios covered). Compared: rounds.json, ground_truth.json and meta.json byte-for-byte; metrics.json with the
wall-clock fields (cost.seconds_total, cost.seconds_per_round) removed. Results: results/p5/analysis/repro.json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fdia.pipeline.p4 import load_models                                   # noqa: E402
from fdia.pipeline.p5 import run_p5                                        # noqa: E402
from fdia.pipeline.p5_matrix import cal_key, cal_overrides, canonical_prepared, job_cfg   # noqa: E402
from fdia.pipeline.p0 import prepare                                      # noqa: E402

KEYS = ("set", "method", "scenario", "seed", "K", "partition", "fraction", "role", "reference", "setting")


def strip(m):
    m["cost"].pop("seconds_total", None); m["cost"].pop("seconds_per_round", None)
    return m


def main():
    models = load_models(ROOT / "results/p4/gnn")
    sample, seen = [], set()
    for s in ("main", "shifted", "scale", "majority", "loo", "sensitivity"):
        f = ROOT / f"results/p5/index/{s}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        first_seed = min(r["seed"] for r in rows)
        for r in sorted(rows, key=lambda r: (r["partition"], str(r["fraction"]))):
            k = (s, r["method"], r["scenario"], r["reference"], r["setting"])
            if r["seed"] == first_seed and r["partition"] == rows[0]["partition"] and k not in seen:
                seen.add(k); sample.append(r)
    out_dir = ROOT / "results/p5/repro_runs"
    res, prepared = [], {}
    t0 = time.time()
    for r in sample:
        job = {k: r[k] for k in KEYS}
        cfg = job_cfg(ROOT, job, cal_overrides(ROOT, *cal_key(job)))
        pk = (job["K"], job["partition"])
        if pk not in prepared:
            prepared[pk] = canonical_prepared(ROOT, *pk)
        run_p5(cfg, ROOT, prepared[pk], models, out_dir / job["set"], job["set"], job["setting"])
        a, b = ROOT / "results/p5/runs" / job["set"] / r["run_id"], out_dir / job["set"] / r["run_id"]
        same = {f: (a / f).read_bytes() == (b / f).read_bytes() for f in ("rounds.json", "ground_truth.json", "meta.json")}
        same["metrics.json(minus wall-clock)"] = (strip(json.loads((a / "metrics.json").read_text())) ==
                                                  strip(json.loads((b / "metrics.json").read_text())))
        res.append({"run_id": r["run_id"], **same, "identical": all(same.values())})
    doc = {"runs_compared": len(res), "all_identical": all(x["identical"] for x in res),
           "excluded_fields": ["metrics.cost.seconds_total", "metrics.cost.seconds_per_round"],
           "seconds": time.time() - t0, "runs": res}
    (ROOT / "results/p5/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/p5/analysis/repro.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("runs_compared", "all_identical", "seconds")}))


if __name__ == "__main__":
    main()
