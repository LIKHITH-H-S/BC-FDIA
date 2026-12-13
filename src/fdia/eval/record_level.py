"""Record-level evaluation of a global model on the held-out evaluation sets.

Every result names its scope (original | derived_attack | full | balanced), per the P0 provenance rules.
In P1 these are `clean_classifier_metrics`: the record classifier trained without malicious clients.
They are NOT FDIA attack-detection metrics under adversarial clients (those start in P2).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ..attacks.eval_sets import EVAL_SCOPES, EvalSet, select_scope
from ..data.preprocess import NominalRanges, scale
from .metrics import confusion_metrics


def _probs(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    model.eval()
    with torch.no_grad():
        logits = model(xt)
    return torch.sigmoid(logits).numpy(), logits.numpy()


def _loss(logits: np.ndarray, y: np.ndarray) -> float:
    return float(nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(y.astype(np.float32))).item())


def score_scope(model, es: EvalSet, ranges: NominalRanges, features: list[str], scope: str,
                threshold: float) -> dict:
    df = select_scope(es.records, scope)
    X = scale(df[features].to_numpy(float), ranges)
    y = df.y.to_numpy().astype(int)
    p, logits = _probs(model, X)
    out = {"scope": scope, "scope_definition": EVAL_SCOPES[scope], "records": int(len(df)),
           "independent_samples": int(df.is_independent_sample.sum()), "threshold": threshold,
           "loss": _loss(logits, y), **confusion_metrics(y, (p >= threshold).astype(int))}
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return out


def evaluate_eval_set(model, es: EvalSet, ranges: NominalRanges, features: list[str], threshold: float) -> dict:
    scopes = {s: score_scope(model, es, ranges, features, s, threshold) for s in EVAL_SCOPES}
    per_primitive = {}
    der = es.records[es.records.origin == "derived_attack"]
    for prim in sorted(der.primitive.unique()):
        df = der[der.primitive == prim]
        p, _ = _probs(model, scale(df[features].to_numpy(float), ranges))
        per_primitive[prim] = {"scope": "derived_attack", "records": int(len(df)),
                               "detection_rate": float(((p >= threshold).astype(int) == 1).mean())}
    return {"scopes": scopes, "per_primitive_derived_copies": per_primitive}


def quick_scores(model, es: EvalSet, ranges: NominalRanges, features: list[str], threshold: float,
                 scope: str = "balanced") -> dict:
    s = score_scope(model, es, ranges, features, scope, threshold)
    return {"scope": scope, "loss": s["loss"], "accuracy": s["accuracy"]}
