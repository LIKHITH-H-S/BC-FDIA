"""Confusion-matrix metrics. Undefined values are None (never 0), as the output contract requires."""
from __future__ import annotations

import math

import numpy as np


def _div(a: float, b: float):
    return None if b == 0 else a / b


def confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    f1 = None if precision is None or recall is None or (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    bal = None if recall is None or specificity is None else (recall + specificity) / 2
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = None if denom == 0 else (tp * tn - fp * fn) / denom
    return {
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "support": n, "positives": tp + fn, "negatives": tn + fp,
        "accuracy": _div(tp + tn, n), "precision": precision, "recall": recall, "sensitivity": recall,
        "specificity": specificity, "f1": f1,
        "fpr": None if specificity is None else 1 - specificity,
        "fnr": None if recall is None else 1 - recall,
        "balanced_accuracy": bal, "mcc": mcc,
    }
