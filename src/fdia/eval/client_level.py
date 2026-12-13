"""Client-level evaluation of logged trust decisions against ground truth (evaluation only).

This module is the only place where ground truth meets trust output, and it runs after the FL run.
Units are client-rounds. Two labels: identity (`is_malicious`) and per-round activity (`active`).
Prediction = the method's logged exclusion decision. A continuous score (1 - trust) gives ROC-AUC for
every method, including M2, which never excludes. Record-level metrics are not mixed in here.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .metrics import confusion_metrics

_SCORE_KEY = {"M2": "T", "M3": "T_cur", "M4": "T_mem", "M5": "T_mem"}


def evaluate_trust(ground_truth: dict, histories: dict) -> dict:
    ident = {c["client_id"]: bool(c["is_malicious"]) for c in ground_truth["clients"]}
    active = {(r["round"], c["client_id"]): bool(c["active"]) for r in ground_truth["rounds"] for c in r["clients"]}
    out = {"unit": "client-round", "level": "client", "note": "evaluation only; computed after the run",
           "attackers": sorted(c for c, m in ident.items() if m), "methods": {}}
    for m, h in histories.items():
        y_id, y_act, score, excl, trust_h, trust_m = [], [], [], [], [], []
        for e in h.rounds:
            for rec in e["clients"]:
                cid = rec["client_id"]
                t = rec[_SCORE_KEY[m]]
                y_id.append(ident[cid]); y_act.append(active[(e["round"], cid)]); score.append(1.0 - t)
                excl.append(bool(rec["excluded"]) if rec["excluded"] is not None else None)
                (trust_m if ident[cid] else trust_h).append(t)
        y_id, y_act = np.array(y_id), np.array(y_act)
        res = {"trust_signal": _SCORE_KEY[m],
               "mean_trust_honest": float(np.mean(trust_h)) if trust_h else None,
               "mean_trust_malicious": float(np.mean(trust_m)) if trust_m else None,
               "roc_auc_identity": float(roc_auc_score(y_id, score)) if len(set(y_id)) == 2 else None,
               "roc_auc_active": float(roc_auc_score(y_act, score)) if len(set(y_act)) == 2 else None}
        if all(x is not None for x in excl) and m != "M2":
            pred = np.array(excl, dtype=int)
            res["exclusion_vs_identity"] = confusion_metrics(y_id.astype(int), pred)
            res["exclusion_vs_active"] = confusion_metrics(y_act.astype(int), pred)
            res["honest_false_exclusion_rate"] = float(pred[~y_id].mean()) if (~y_id).any() else None
            res["malicious_clients_ever_excluded"] = sorted(
                {rec["client_id"] for e in h.rounds for rec in e["clients"] if rec["excluded"] and ident[rec["client_id"]]})
        else:
            res["exclusion"] = "not applicable (M2 never excludes)" if m == "M2" else "no thresholds (calibration run)"
        out["methods"][m] = res
    return out
