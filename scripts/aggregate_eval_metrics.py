"""Aggregate the research evaluation into standard performance metrics, from the stored experiment outputs.

Accuracy, precision, recall, F1 and a confusion matrix per method, pooled over the stored P5 runs. Nothing
here re-runs an experiment, re-trains a model or recomputes a prediction: every number is read from a stored
`metrics.json`, and the derivation is checked against a second stored figure so a mistake cannot pass
silently.

Two evaluation levels are aggregated, because they answer different questions and have different classes:

  record level  - the global model classifying test records as normal or FDIA. Each run's balanced test set
                  holds 150 original and 150 injected records. The stored metrics give precision and recall;
                  the confusion counts follow exactly from those and the known support, and every
                  reconstruction is validated against the run's own stored accuracy before it is used.
  client level  - the system deciding whether to exclude a client in a round, over client-rounds. The
                  confusion counts are stored directly, so they are summed as they are.

Pooling is by summing counts, so a method's matrix is the real total over its runs rather than an average of
ratios; the metrics are then computed from the pooled counts.

Written to results/p14/ - it derives from the frozen tree and never writes into it.

Usage: PYTHONPATH=src python scripts/aggregate_eval_metrics.py [--out results/p14/evaluation_metrics.json]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = ("main", "shifted", "scale", "majority", "loo", "sensitivity")
# The record-level test set is fixed and balanced by construction in P0: 150 originals + 150 injected copies.
COMBINED_MODEL = "M8"
RECORD_POSITIVES = 150
RECORD_NEGATIVES = 150
TOLERANCE = 5e-3           # reconstruction must reproduce the stored accuracy to this absolute tolerance


def record_confusion(precision: float | None, recall: float | None,
                     accuracy: float | None) -> dict | None:
    """Exact confusion counts for one run's record-level evaluation, validated against stored accuracy.

    tp = recall * positives, and tp + fp = tp / precision, so every count follows from the stored figures.
    Returns None when a figure is missing or the reconstruction fails its check - never a guess.
    """
    if precision is None or recall is None or accuracy is None or precision <= 0:
        return None
    tp = round(recall * RECORD_POSITIVES)
    predicted_positive = round(tp / precision) if tp else 0
    fp = predicted_positive - tp
    fn = RECORD_POSITIVES - tp
    tn = RECORD_NEGATIVES - fp
    if min(tp, fp, fn, tn) < 0:
        return None
    check = (tp + tn) / (RECORD_POSITIVES + RECORD_NEGATIVES)
    if abs(check - accuracy) > TOLERANCE:
        return None                       # the derivation disagrees with the stored metric: discard it
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_from_counts(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    total = tp + fp + fn + tn
    pos, neg = tp + fn, tn + fp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / pos if pos else None
    return {
        "accuracy": (tp + tn) / total if total else None,
        "precision": precision,
        "recall": recall,
        "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
        "specificity": tn / neg if neg else None,
        "balanced_accuracy": (((tp / pos) + (tn / neg)) / 2) if pos and neg else None,
        "support": total, "positives": pos, "negatives": neg,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/p14/evaluation_metrics.json")
    a = ap.parse_args()
    t0 = time.time()

    record: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    client: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    counted = defaultdict(lambda: {"record_runs": 0, "client_runs": 0})
    seen = skipped_record = skipped_client = 0
    missing_files = 0

    for s in SETS:
        index = ROOT / f"results/p5/index/{s}.jsonl"
        if not index.is_file():
            continue
        for line in index.read_text().splitlines():
            row = json.loads(line)
            seen += 1
            f = ROOT / "results/p5/runs" / row["set"] / row["run_id"] / "metrics.json"
            if not f.is_file():
                missing_files += 1
                continue
            m = json.loads(f.read_text())
            method = m["method"]
            rl = m.get("record_level") or {}
            rc = record_confusion(rl.get("precision"), rl.get("recall"), rl.get("accuracy"))
            if rc is None:
                skipped_record += 1
            else:
                for k in rc:
                    record[method][k] += rc[k]
                counted[method]["record_runs"] += 1
            cl = ((m.get("client_level") or {}).get("identity_view") or {}).get("confusion")
            if not cl:
                skipped_client += 1
            else:
                for k in ("tp", "fp", "fn", "tn"):
                    client[method][k] += int(cl[k])
                counted[method]["client_runs"] += 1

    methods = sorted(set(record) | set(client), key=lambda m: (len(m), m))
    doc = {
        "kind": "Research evaluation - standard performance metrics",
        # The final proposed model: trust + coordination + GNN + trust-aware aggregation combined. Named
        # here so the interface presents it without spelling an internal method identifier.
        "combined_model": {"key": COMBINED_MODEL, "label": "Combined Proposed Model",
                           "components": ["trust scoring", "coordination detection",
                                          "GNN client classification", "trust-aware aggregation"]},
        "source": "stored P5 run metrics; no experiment was re-run and no prediction recomputed",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runs_in_index": seen, "runs_with_metrics_on_disk": seen - missing_files,
        "runs_without_metrics_file": missing_files,
        "levels": {
            "record": {
                "question": "does the global model classify a test record as FDIA or normal?",
                "unit": "test record",
                "classes": {"positive": "FDIA record", "negative": "Normal record"},
                "support_per_run": {"positives": RECORD_POSITIVES, "negatives": RECORD_NEGATIVES},
                "derivation": "counts reconstructed per run from the stored precision and recall and the "
                              "fixed balanced support, then validated against that run's stored accuracy "
                              f"(tolerance {TOLERANCE}); runs failing the check are excluded",
                "runs_excluded_by_the_check": skipped_record,
            },
            "client": {
                "question": "does the system exclude a client that is an attacker?",
                "unit": "client-round",
                "classes": {"positive": "Attacker client", "negative": "Honest client"},
                "derivation": "confusion counts summed exactly as stored in each run's metrics.json "
                              "(client_level.identity_view.confusion)",
                "runs_without_a_detector": skipped_client,
            },
        },
        "methods": {},
    }
    for m in methods:
        entry = {"runs": counted[m]}
        if counted[m]["record_runs"]:
            entry["record"] = {"confusion": dict(record[m]), **metrics_from_counts(record[m])}
        if counted[m]["client_runs"]:
            entry["client"] = {"confusion": dict(client[m]), **metrics_from_counts(client[m])}
        doc["methods"][m] = entry
    doc["seconds"] = round(time.time() - t0, 1)

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"  pooled {doc['runs_with_metrics_on_disk']} of {seen} runs; "
          f"{skipped_record} excluded by the record-level check")
    for m in methods:
        e = doc["methods"][m]
        r = e.get("record")
        if r:
            print(f"  {m:24s} record: acc={r['accuracy']:.4f} prec={r['precision']:.4f} "
                  f"rec={r['recall']:.4f} f1={r['f1']:.4f}  "
                  f"tp={r['confusion']['tp']} fp={r['confusion']['fp']} "
                  f"fn={r['confusion']['fn']} tn={r['confusion']['tn']}")
    print(json.dumps({"out": a.out, "methods": len(methods)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
