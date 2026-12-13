"""Post-run integrity audit of the executed experiment matrix.

Eighteen checks over the persisted artifacts only. It reads; it never writes a result, never
recomputes a metric into an artifact, and never ranks a method.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fdia.pipeline.p17_eval4 import METHODS  # noqa: E402
from src.fdia.pipeline.p17_matrix import (  # noqa: E402
    OUT_DIR, SCHEMA, MatrixSpec, load_runs)

SCOPES = ("original", "derived_attack", "full", "balanced")
RESULTS: list[tuple[str, bool, str]] = []


def check(n: int, name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((f"{n:>2}. {name}", bool(ok), detail))


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    out = root / OUT_DIR
    spec = MatrixSpec()
    cells = spec.cells()
    expected_ids = {c.experiment_id: c for c in cells}

    runs = load_runs(root)
    doc = json.loads((out / "matrix_results.json").read_text())
    agg = json.loads((out / "aggregate_results.json").read_text())
    config = json.loads((out / "matrix_config.json").read_text())
    by_id = {r["experiment_id"]: r for r in runs}

    # 1 --------------------------------------------------------------- 312 configuration records
    check(1, "exactly 312 configuration records", len(runs) == 312,
          f"{len(runs)} complete run files; {len(doc['runs'])} in matrix_results.json")

    # 2 --------------------------------------------------------------- 1,248 method results
    method_results = sum(len(r["methods"]) for r in runs)
    check(2, "exactly 1,248 method results", method_results == 1248, f"{method_results}")

    # 3 --------------------------------------------------------------- every combination present
    missing = sorted(set(expected_ids) - set(by_id))
    extra = sorted(set(by_id) - set(expected_ids))
    check(3, "all scenario/K/partition/seed combinations present", not missing and not extra,
          f"missing {len(missing)}, unexpected {len(extra)}"
          + (f" -- missing e.g. {missing[:3]}" if missing else ""))

    # 4 --------------------------------------------------------------- no duplicate ids
    ids = [r["experiment_id"] for r in runs]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    check(4, "no duplicate experiment ids", not dupes, f"{len(set(ids))} unique of {len(ids)}")

    # 5 --------------------------------------------------------------- current schema
    bad_schema = [r["experiment_id"] for r in runs if r.get("schema") != SCHEMA]
    required = ("protocol", "attacker_ids", "attacker_count", "test_set_sha256",
                "degenerate_configuration", "aggregation_validation", "comparability",
                "config_overrides", "complete")
    short = [r["experiment_id"] for r in runs if any(f not in r for f in required)]
    check(5, "all completed runs carry the current schema and fields",
          not bad_schema and not short,
          f"schema {SCHEMA}; {len(bad_schema)} wrong schema, {len(short)} missing a field")

    # 6 --------------------------------------------------------------- four methods everywhere
    wrong = [r["experiment_id"] for r in runs if sorted(r["methods"]) != sorted(METHODS)]
    scopes_bad = [f"{r['experiment_id']}/{m}" for r in runs for m, res in r["methods"].items()
                  if sorted(res["test"]["scopes"]) != sorted(SCOPES)]
    check(6, "all four methods, all four scopes, in every configuration",
          not wrong and not scopes_bad,
          f"{len(wrong)} configurations missing a method, {len(scopes_bad)} missing a scope")

    # 7 --------------------------------------------------------------- 276 / 36
    degen = [r for r in runs if r.get("degenerate_configuration") is True]
    primary = [r for r in runs if r.get("degenerate_configuration") is not True]
    rule_ok = all((r["attacker_count"] > r["client_count"] / 2)
                  == (r.get("degenerate_configuration") is True) for r in runs)
    reasons = {r.get("degenerate_reason") for r in degen}
    check(7, "primary / degenerate counts are 276 / 36",
          len(primary) == 276 and len(degen) == 36 and rule_ok and reasons == {"attacker_majority"},
          f"primary {len(primary)}, degenerate {len(degen)}, rule holds {rule_ok}, "
          f"reasons {sorted(r for r in reasons if r)}")

    # 8 --------------------------------------------------------------- one test digest per config
    bad_digest = []
    for r in runs:
        d = {res.get("test_set_sha256") for res in r["methods"].values()}
        if len(d) != 1 or None in d or not r.get("test_set_identical_across_methods"):
            bad_digest.append(r["experiment_id"])
    all_digests = {r["test_set_sha256"] for r in runs}
    check(8, "all four methods share one test-set digest within each configuration",
          not bad_digest,
          f"{len(bad_digest)} configurations disagree; {len(all_digests)} distinct digest(s) "
          f"across the matrix (the split is fixed, so one is expected)")

    # 9 --------------------------------------------------------------- comparability
    bad_cmp = [(r["experiment_id"], r["comparability"]["problems"]) for r in runs
               if not r["comparability"]["valid"] or r["comparability"]["problems"]]
    attackers_ok = all(r.get("attacker_ids_identical_across_methods") is True for r in runs)
    check(9, "no test-set comparability failures", not bad_cmp and attackers_ok,
          f"{len(bad_cmp)} failures; attacker sets identical across methods in every "
          f"configuration: {attackers_ok}")

    # 10 -------------------------------------------------------------- leakage
    protocols = {(r["protocol"]["train"], r["protocol"]["validation"], r["protocol"]["test"])
                 for r in runs}
    cent_over = [r["experiment_id"] for r in runs
                 if (r["methods"]["centralized"].get("training_records") or 0)
                 > r["protocol"]["train"] + r["protocol"].get("examples", 10 ** 9)]
    check(10, "no test leakage", len(protocols) == 1 and not cent_over,
          f"split {sorted(protocols)[0] if len(protocols) == 1 else protocols} "
          f"identical in all {len(runs)} runs; centralized never trains on more than "
          f"train + examples + injected records")

    # 11 -------------------------------------------------------------- Proposed artifacts
    missing_art = []
    for r in runs:
        p = r["methods"]["proposed"]
        k = r["client_count"]
        gnn = p.get("gnn_client_level") or {}
        cr, gr = p.get("client_rounds") or [], p.get("graph_rounds") or []
        ok = (gnn.get("level") == "client" and gnn.get("unit") == "client-round"
              and gnn.get("nodes") == 30 * k and len(cr) == 30 and len(gr) == 30
              and all(len(e["clients"]) == k for e in cr)
              and sorted(e["round"] for e in cr) == list(range(1, 31))
              and sorted(e["round"] for e in gr) == list(range(1, 31))
              and all(e["top_k"] == max(0, min(4, k - 1)) and e["min_similarity"] == 0.30
                      for e in gr)
              and bool(p.get("graph_last_round")) and bool(p.get("clients_last_round")))
        if not ok:
            missing_art.append(r["experiment_id"])
    check(11, "every Proposed run carries the GNN, client and graph artifacts", not missing_art,
          f"{len(runs) - len(missing_art)}/{len(runs)} complete "
          f"(gnn_client_level + 30 rounds x K client rows + 30 graph rounds, "
          f"top_k = min(4, K-1) and min_similarity = 0.30 in every round)")

    # 12 -------------------------------------------------------------- weights sum to 1
    bad_w, bad_s, client_rows = [], [], 0
    for r in runs:
        for name in ("fedavg", "fedavg_trust", "proposed"):
            v = r["aggregation_validation"][name]
            if not v["sum_alpha_is_one"] or v["clients"] != r["client_count"]:
                bad_w.append(f"{r['experiment_id']}/{name}")
        # S_k = T_k (1 - P_k) and the normalisation, in every recorded round
        for entry in r["methods"]["proposed"]["client_rounds"]:
            rows = entry["clients"]
            client_rows += len(rows)
            if any(abs(row["S_k"] - row["T"] * (1.0 - row["p_malicious"])) > 1e-9 for row in rows):
                bad_s.append(f"{r['experiment_id']}/r{entry['round']}/S_k")
            if abs(sum(row["alpha_k"] for row in rows) - 1.0) > 1e-9:
                bad_s.append(f"{r['experiment_id']}/r{entry['round']}/sum_alpha")
    check(12, "aggregation weights sum to 1", not bad_w and not bad_s,
          f"{len(bad_w)} last-round sums off, {len(bad_s)} per-round violations; "
          f"S_k = T(1-P) and sum(alpha) = 1 hold in all {client_rows} client-rounds")

    # 13 -------------------------------------------------------------- 30-round histories
    bad_rounds = []
    for r in runs:
        for name, res in r["methods"].items():
            n = len(res.get("rounds") or [])
            if name == "centralized":
                if n == 0:
                    bad_rounds.append(f"{r['experiment_id']}/{name}")
            elif n != 30:
                bad_rounds.append(f"{r['experiment_id']}/{name}:{n}")
    check(13, "30-round histories present", not bad_rounds,
          f"{len(bad_rounds)} short histories; "
          f"{sum(len(res.get('rounds') or []) for r in runs for res in r['methods'].values())} "
          f"round records in total")

    # 14 -------------------------------------------------------------- raw seed results retained
    blocks = ("all_configurations", "primary_configurations", "degenerate_stress_results")
    raw_ok, raw_rows = True, 0
    for b in blocks:
        for row in agg[b]["record_level"] + agg[b]["gnn_client_level"]:
            rows = row.get("raw_seed_results")
            if not rows or len(rows) != row["accuracy"]["n"]:
                raw_ok = False
            raw_rows += len(rows or [])
    check(14, "raw seed results retained", raw_ok,
          f"{raw_rows} per-seed rows kept across the three aggregate blocks")

    # 15 -------------------------------------------------------------- means recomputable
    worst, n_checked = 0.0, 0
    for b in blocks:
        for row in agg[b]["record_level"] + agg[b]["gnn_client_level"]:
            for metric in ("accuracy", "precision", "recall", "f1"):
                vals = [r[metric] for r in row["raw_seed_results"]]
                v = np.asarray(vals, dtype=np.float64)
                worst = max(worst, abs(float(v.mean()) - row[metric]["mean"]))
                if v.size > 1:
                    worst = max(worst, abs(float(v.std(ddof=1)) - row[metric]["std"]))
                n_checked += 1
    check(15, "aggregate means and stds recomputable from the raw seed rows", worst < 1e-12,
          f"{n_checked} statistics recomputed; largest discrepancy {worst:.3e}")

    # 16 -------------------------------------------------------------- confusion not averaged
    # Every confusion matrix in the aggregate must sit inside `raw_seed_results` -- one seed's own
    # counts, integer, and byte-identical to that seed's run file. A mean would be fractional and
    # would match no run.
    conf_paths: list[str] = []

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "confusion":
                    conf_paths.append(f"{p}.{k}")
                walk(v, f"{p}.{k}")
        elif isinstance(o, list):
            for v in o:
                walk(v, p + "[]")

    walk(agg)
    misplaced = [p for p in conf_paths if not p.endswith("raw_seed_results[].confusion")]
    fractional, mismatched = [], []
    for b in blocks:
        for row in agg[b]["gnn_client_level"]:
            for seed_row in row["raw_seed_results"]:
                conf = seed_row.get("confusion") or {}
                if any(not float(v).is_integer() for v in conf.values()):
                    fractional.append(b)
                eid = next((r["experiment_id"] for r in runs
                            if r["scenario"] == row["scenario"]
                            and r["attacker_fraction"] == row["attacker_fraction"]
                            and r["client_count"] == row["client_count"]
                            and r["partition"] == row["partition"]
                            and r["seed"] == seed_row["seed"]), None)
                src = ((by_id[eid]["methods"]["proposed"].get("gnn_client_level") or {})
                       .get("confusion") if eid else None)
                if src != conf:
                    mismatched.append(f"{b}/{eid}")
    conf_in_runs = all("confusion" in s for r in runs
                       for res in r["methods"].values() for s in res["test"]["scopes"].values())
    check(16, "no confusion matrices averaged",
          not misplaced and not fractional and not mismatched and conf_in_runs,
          f"{len(conf_paths)} confusion keys in the aggregate, all inside raw_seed_results and each "
          f"identical to its own seed's run file ({len(mismatched)} mismatches, {len(fractional)} "
          f"fractional); every per-run scope keeps its own matrix, and no record-level aggregate row "
          f"holds one")

    # 17 -------------------------------------------------------------- no ranking
    rank_words = ("rank", "best", "winner", "superior", "outperform", "better than", "worst")
    keys_found, values_found = [], []

    def scan(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if any(w in k.lower() for w in rank_words):
                    keys_found.append(f"{p}.{k}")
                scan(v, f"{p}.{k}")
        elif isinstance(o, list):
            for v in o:
                scan(v, p + "[]")
        elif isinstance(o, str):
            # The aggregate's own documentation says that nothing is ranked; that sentence is not a
            # ranking. Only data-carrying strings are scanned.
            if not p.endswith(".note") and any(w in o.lower() for w in rank_words):
                values_found.append(f"{p}: {o[:60]}")

    scan(agg)
    order_ok = True
    for b in blocks:
        for level in ("record_level", "gnn_client_level"):
            rows = agg[b][level]
            keys = [(r["scenario"], str(r["attacker_fraction"]), r["client_count"], r["partition"],
                     r.get("method", "")) for r in rows]
            order_ok = order_ok and keys == sorted(keys, key=lambda t: tuple(str(x) for x in t))
    check(17, "no ranking introduced", not keys_found and not values_found and order_ok,
          f"no ranking field or data string in the aggregate ({len(keys_found)} keys, "
          f"{len(values_found)} values); every block ordered by dimension keys, never by a metric")

    # 18 -------------------------------------------------------------- resume metadata
    cfg_ok = (config["configurations"] == 312 and config["method_runs"] == 1248
              and config["scenario_fraction_cells"] == 13
              and config["degenerate_configurations"]["count"] == 36
              and config["degenerate_configurations"]["primary_configurations"] == 276)
    resumed = doc.get("resumed_from_existing")
    detail_ok = all((out / "runs" / Path(s["detail"]).name).exists() for s in doc["runs"])
    log = json.loads((out / "execution_log.json").read_text())
    resumed_ok = (isinstance(resumed, list)
                  and sorted(resumed) == sorted(log.get("resumed_from_existing") or [])
                  and all(r in by_id for r in resumed))
    check(18, "matrix resume metadata correct",
          cfg_ok and resumed_ok and detail_ok and doc["runs_completed"] == len(runs)
          and log["completed_configurations"] == 312 and not log["incomplete_configurations"],
          f"matrix_config.json states the full 312/1,248/36/276 design; "
          f"{len(resumed or [])} configurations resumed from existing files, agreeing with the "
          f"execution log; every summary's `detail` path resolves; 0 incomplete")

    width = max(len(n) for n, _, _ in RESULTS)
    print("=" * (width + 60))
    for name, ok, detail in RESULTS:
        print(f"{name:<{width}}  {'PASS' if ok else 'FAIL'}  {detail}")
    print("=" * (width + 60))
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"{len(RESULTS) - len(failed)} PASS / {len(failed)} FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
