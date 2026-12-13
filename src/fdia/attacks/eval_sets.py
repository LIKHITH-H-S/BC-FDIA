"""Labelled FDIA evaluation sets (validation and test).

Use 1 of injection: labelled examples, y = 1 for every injected copy, y = 0 for unaltered records.
Built once from split.data_seed only, so they are identical for every run, method and scenario.

Provenance: the split holds 150 ORIGINAL held-out records per set. Each original appears once as
itself (origin="original", y=0, is_independent_sample=True) and once per primitive as a DERIVED
attacked copy (origin="derived_attack", y=1, is_independent_sample=False) that points back to it
through original_record_id and base_row_index. Derived copies are evaluation artefacts, not new data:
they are never client data and never count towards dataset size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..seeding import rng
from .injector import AttackSpace, inject_per_record

_SPLIT_KEYS = {"val": 1, "test": 2}


# Evaluation scopes every future metric must name (stored with the metric). [REC]
EVAL_SCOPES = {
    "original": "the 150 original held-out records only (all clean, y = 0)",
    "derived_attack": "the 450 derived attacked copies only (y = 1), 150 per primitive",
    "full": "all 600 evaluation records: 150 originals + 450 derived attacked copies",
    "balanced": "headline subset: 150 originals + 50 derived copies per primitive (150), 300 records",
}


def select_scope(records: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "original":
        return records[records.origin == "original"]
    if scope == "derived_attack":
        return records[records.origin == "derived_attack"]
    if scope == "full":
        return records
    if scope == "balanced":
        return records[records.in_balanced_subset]
    raise ValueError(f"unknown evaluation scope {scope}; choose from {sorted(EVAL_SCOPES)}")


@dataclass
class EvalSet:
    name: str                 # "val" | "test"
    records: pd.DataFrame     # record_id, base_row_index, y, primitive, in_balanced_subset, <raw features>
    ground_truth: list[dict]  # full per-record parameters (vectors included)


def build_eval_set(name: str, base_idx: np.ndarray, features_raw: np.ndarray, feature_names: list[str],
                   space: AttackSpace, cfg: Config, eval_seed: int) -> EvalSet:
    g = rng(eval_seed, _SPLIT_KEYS[name])
    X = features_raw[base_idx]
    rows: list[dict] = []
    gt: list[dict] = []
    def prov(rid, b, origin, orig_id):
        return {"record_id": rid, "source_split": name, "base_row_index": int(b), "origin": origin,
                "original_record_id": orig_id, "is_independent_sample": origin == "original"}

    for b, x in zip(base_idx, X):
        rid = f"{name}-{int(b):04d}-orig"
        rows.append({**prov(rid, b, "original", rid), "y": 0, "primitive": "none", **dict(zip(feature_names, x))})
        gt.append({**prov(rid, b, "original", rid), "y": 0, "primitive": None, "params": None})
    for prim in cfg.eval_sets.primitives:
        Xi, params = inject_per_record(X, prim, space, g, cfg.attack)
        for b, xi, p in zip(base_idx, Xi, params):
            rid, orig = f"{name}-{int(b):04d}-{prim}", f"{name}-{int(b):04d}-orig"
            rows.append({**prov(rid, b, "derived_attack", orig), "y": 1, "primitive": prim,
                         **dict(zip(feature_names, xi))})
            gt.append({**prov(rid, b, "derived_attack", orig), "y": 1, "primitive": prim, "params": p})
    df = pd.DataFrame(rows)
    # Balanced headline subset: every clean record + balanced_per_primitive injected copies per primitive.
    k = cfg.eval_sets.balanced_per_primitive
    chosen: set[str] = set(df.loc[df.y == 0, "record_id"])
    for prim in cfg.eval_sets.primitives:
        ids = df.loc[df.primitive == prim, "record_id"].to_numpy()
        if k > len(ids):
            raise ValueError(f"balanced_per_primitive={k} exceeds {len(ids)} {prim} records")
        chosen |= set(g.choice(ids, size=k, replace=False).tolist())
    df.insert(8, "in_balanced_subset", df.record_id.isin(chosen))
    flags = dict(zip(df.record_id, df.in_balanced_subset))
    for item in gt:
        item["in_balanced_subset"] = bool(flags[item["record_id"]])
    return EvalSet(name, df, gt)


def manifest(es: EvalSet) -> dict:
    r = es.records
    return {
        "split": es.name,
        "original_held_out_records": int((r.origin == "original").sum()),
        "derived_attack_records": int((r.origin == "derived_attack").sum()),
        "total_evaluation_records": int(len(r)),
        "independent_samples": int(r.is_independent_sample.sum()),
        "derived_per_primitive": r.loc[r.origin == "derived_attack", "primitive"].value_counts().sort_index().to_dict(),
        "balanced_subset": {"records": int(r.in_balanced_subset.sum()),
                            "original": int((r.in_balanced_subset & (r.origin == "original")).sum()),
                            "derived_attack": int((r.in_balanced_subset & (r.origin == "derived_attack")).sum())},
        "scopes": EVAL_SCOPES,
        "rules": [
            "derived attacked copies are evaluation artefacts derived from held-out originals, not new samples",
            "neither originals nor derived copies ever enter client training",
            "dataset-size claims count original records only",
            "every metric must state its scope: original | derived_attack | full | balanced",
        ],
    }
