"""P8 reproducibility verification, without rerunning the P5 matrix.

What this script does and does not do:
  * it REBUILDS artifacts in memory for comparison only (`write=False`) and never overwrites a stored file;
  * it does NOT rerun the 2,570-run P5 matrix, and it does not re-derive P5 run ids or config hashes by
    changing anything - it recomputes them and checks they still match what is stored;
  * the existing "220/220 sampled runs byte-identical" result is EXISTING P5 evidence from the P5 phase. It is
    reported here as such, and is not a new reproduction of the whole matrix.

Checks: canonical client ordering, canonical serialization, hashing, ledger construction (byte comparison
against the stored ledger), config_hash stability, one short P5 run repeated in memory, and that the API reads
without modifying.

Usage: PYTHONPATH=src python scripts/repro_p8.py [--json results/p8/reproducibility.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
DEMO = ("main", "M8_C_coordinated_K10_iid_s100_144d10fe")


def tree_digest(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file():
                h.update(str(f).encode())
                h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def short_run(method="M8", scenario="C_coordinated", rounds=4):
    from conftest import cfg_for
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p4 import load_models
    from fdia.pipeline.p5 import run_p5
    cfg = cfg_for(scenario, **{"trust.calibration_file": "results/calibration/K10_iid_p4.json",
                               "coordination.calibration_file":
                                   "results/calibration/coordination_K10_iid_p4.json",
                               "method.name": method, "seeds.run_seed": 100, "fl.rounds": rounds,
                               "fl.save_updates": False, "fl.save_global_models": False})
    return run_p5(cfg, ROOT, prepared_once(), load_models(ROOT / "results/p4/gnn"), None, "p8_repro")


_PREP = {}


def prepared_once():
    from conftest import cfg_for
    from fdia.pipeline.p0 import prepare
    if "p" not in _PREP:
        _PREP["p"] = prepare(cfg_for(), ROOT, write=False)
    return _PREP["p"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/p8/reproducibility.json")
    a = ap.parse_args()
    t0 = time.time()
    from fdia.api.store import Store
    from fdia.config import config_hash
    from fdia.ledger.block import LedgerCfg
    from fdia.ledger.canonical import canonical_bytes, digest
    from fdia.ledger.chain import verify_chain
    from fdia.pipeline.p5_matrix import cal_key, cal_overrides, job_cfg
    from fdia.pipeline.p6 import build_one

    store = Store(ROOT)
    watched = [ROOT / "results/p5", ROOT / "results/p6", ROOT / "results/p4", ROOT / "results/calibration"]
    before_all = tree_digest(watched)
    out = {"kind": "P8 reproducibility verification",
           "p5_matrix_rerun": False,
           "scope_note": "artifacts are rebuilt in memory for comparison only; no stored artifact is written",
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": {}}

    # 1 canonical ordering across every stored run
    import glob
    from collections import defaultdict
    cells, alpha, n = defaultdict(set), 0, 0
    for f in glob.glob(str(ROOT / "results/p5/runs/*/*/meta.json")):
        m = json.loads(Path(f).read_text())
        o = tuple(m["canonical_client_order"])
        n += 1
        alpha += int(list(o) == sorted(o))
        cells[(m["set"], m["scenario"], m["seed"], m["num_clients"], m["partition"],
               m["attacker_fraction"], m["setting"])].add(o)
    out["checks"]["canonical_client_ordering"] = {
        "runs_inspected": n, "experiment_cells": len(cells),
        "cells_with_more_than_one_order": sum(1 for v in cells.values() if len(v) > 1),
        "runs_whose_order_is_alphabetical": alpha,
        "deterministic": all(len(v) == 1 for v in cells.values()),
        "content_defined": alpha == 0}

    # 2 canonical serialization and hashing
    blk = store.ledger_file(*DEMO, "ledger")["blocks"][11]
    a1, a2 = canonical_bytes(blk), canonical_bytes(json.loads(json.dumps(blk)))
    out["checks"]["canonical_serialization_and_hashing"] = {
        "round_trip_identical_bytes": a1 == a2, "digest_stable": digest(blk) == digest(json.loads(json.dumps(blk))),
        "bytes": len(a1), "digest": digest(blk)[:16],
        "key_order_independent": digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1}),
        "list_order_significant": digest([1, 2]) != digest([2, 1])}

    # 3 config_hash stability for one run of every set (stored ids must still match)
    rows = []
    for s in ("main", "shifted", "scale", "majority", "loo", "sensitivity"):
        r = json.loads((ROOT / f"results/p5/index/{s}.jsonl").read_text().splitlines()[0])
        job = {k: r[k] for k in ("set", "method", "scenario", "seed", "K", "partition", "fraction", "role",
                                 "reference", "setting")}
        if job["scenario"] == "clean" or job["fraction"] in (0.0, None):
            job["fraction"] = None
        h = config_hash(job_cfg(ROOT, job, cal_overrides(ROOT, *cal_key(job))))
        rows.append({"set": s, "run_id": r["run_id"], "recorded_config_hash": r["config_hash"],
                     "rederived_config_hash": h, "matches": h == r["config_hash"],
                     "run_id_carries_the_hash_prefix": r["run_id"].endswith(h[:8])})
    out["checks"]["config_hash_stability"] = {"sampled_runs": rows,
                                              "all_match": all(x["matches"] for x in rows),
                                              "run_ids_unchanged": all(x["run_id_carries_the_hash_prefix"]
                                                                       for x in rows)}

    # 4 ledger rebuild, byte comparison, original untouched
    cfg = LedgerCfg.from_yaml(ROOT / "config/ledger.yaml")
    before_p6 = tree_digest([ROOT / "results/p6"])
    fresh = build_one(ROOT, ROOT / "results/p5/runs" / DEMO[0] / DEMO[1], cfg, write=False)
    after_p6 = tree_digest([ROOT / "results/p6"])
    d = ROOT / "results/p6" / DEMO[0] / DEMO[1] / "ledger"
    files = {"ledger.json": "_ledger", "ledger_summary.json": "_summary",
             "verification.json": "_verification", "tamper_demo.json": "_tamper"}
    identical = {f: canonical_bytes(json.loads((d / f).read_text())) == canonical_bytes(fresh[k])
                 for f, k in files.items()}
    stored_led = store.ledger_file(*DEMO, "ledger")
    out["checks"]["ledger_rebuild"] = {
        "run": DEMO[1], "rebuilt_in_memory": True, "write_disabled": True,
        "stored_ledger_untouched": before_p6 == after_p6,
        "files_byte_identical": identical,
        "block_hashes_identical": [b["block_hash"] for b in fresh["_ledger"]["blocks"]] ==
                                  [b["block_hash"] for b in stored_led["blocks"]],
        "merkle_roots_identical": [b["merkle_root"] for b in fresh["_ledger"]["blocks"]] ==
                                  [b["merkle_root"] for b in stored_led["blocks"]],
        "nonces_identical": [b["nonce"] for b in fresh["_ledger"]["blocks"]] ==
                            [b["nonce"] for b in stored_led["blocks"]],
        "verification_recomputed": verify_chain(stored_led)["status"],
        "existing_p6_evidence": json.loads((ROOT / "results/p6/index.json").read_text())["ledgers"]}

    # 5 one short P5 run repeated in memory (a determinism spot check, not a matrix rerun)
    r1 = short_run()
    r2 = short_run()
    strip = lambda m: {k: v for k, v in m.items() if k not in ("cost",)}
    out["checks"]["short_run_repeated_in_memory"] = {
        "method": "M8", "scenario": "C_coordinated", "rounds": 4,
        "final_model_hash_identical": r1["meta"]["final_global_model_sha256"] ==
                                      r2["meta"]["final_global_model_sha256"],
        "round_records_identical": r1["ledger"] == r2["ledger"],
        "metrics_identical_excluding_wall_clock": strip(r1["metrics"]) == strip(r2["metrics"]),
        "note": "a 4-round in-memory repeat; the 30-round stored runs were not re-executed here"}

    # 6 API reads do not modify
    from fastapi.testclient import TestClient
    from fdia.api.app import create_app
    before_api = tree_digest(watched)
    c = TestClient(create_app(ROOT))
    urls = ["/api/health", "/api/runs", f"/api/runs/{DEMO[0]}/{DEMO[1]}",
            f"/api/runs/{DEMO[0]}/{DEMO[1]}/rounds/12", f"/api/runs/{DEMO[0]}/{DEMO[1]}/ledger",
            f"/api/runs/{DEMO[0]}/{DEMO[1]}/ledger/verification", "/api/evaluation/summary",
            "/api/evaluation/methods", "/api/ledgers"]
    codes = {u: c.get(u).status_code for u in urls}
    c.post("/api/whatif", json={"set": DEMO[0], "run_id": DEMO[1], "round": 12, "p_malicious": {"c07": 0.0}})
    out["checks"]["api_reads_without_modifying"] = {
        "endpoints": len(urls), "all_200": all(v == 200 for v in codes.values()),
        "whatif_called": True,
        "artifact_digest_before": before_api[:16], "artifact_digest_after": tree_digest(watched)[:16],
        "unchanged": before_api == tree_digest(watched)}

    # 7 existing P5 evidence, reported as existing
    rp = ROOT / "results/p5/analysis/repro.json"
    if rp.exists():
        d5 = json.loads(rp.read_text())
        total = sum(sum(1 for _ in (ROOT / f"results/p5/index/{s}.jsonl").read_text().splitlines())
                    for s in ("main", "shifted", "scale", "majority", "loo", "sensitivity"))
        out["checks"]["existing_p5_evidence"] = {
            "status": "EXISTING P5 EVIDENCE - not produced or repeated by P8",
            "runs_compared_during_p5": d5["runs_compared"], "all_identical": d5["all_identical"],
            "excluded_fields": d5["excluded_fields"],
            "total_runs_in_the_matrix": total,
            "statement": f"{d5['runs_compared']} sampled runs covering every run set, method and scenario were "
                         f"re-executed from scratch during P5 and matched byte-for-byte. This is not a "
                         f"reproduction of all {total} runs, and P8 did not rerun the matrix."}

    out["frozen_tree_unchanged_by_this_script"] = before_all == tree_digest(watched)
    out["seconds"] = round(time.time() - t0, 1)
    failures = []
    for name, ch in out["checks"].items():
        for k, v in ch.items():
            if isinstance(v, bool) and not v and k not in ("content_defined",):
                failures.append(f"{name}.{k}")
            if isinstance(v, dict) and all(isinstance(x, bool) for x in v.values()) and not all(v.values()):
                failures.append(f"{name}.{k}")
    out["failures"] = failures
    out["verdict"] = "OK" if not failures and out["frozen_tree_unchanged_by_this_script"] else "MISMATCH"
    (ROOT / a.json).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.json).write_text(json.dumps(out, indent=1) + "\n")
    for name, ch in out["checks"].items():
        print(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in ch.items()
                                        if isinstance(v, (bool, int)) and not isinstance(v, str))[:150])
    print(json.dumps({"verdict": out["verdict"], "failures": failures,
                      "frozen_tree_unchanged": out["frozen_tree_unchanged_by_this_script"]}))
    return 0 if out["verdict"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
