"""P5 evaluation of one integrated run (evaluation only: reads ground truth AFTER the run).

Client level (unit: client-round, prediction = the method's exclusion decision):
  active view   positives = malicious clients in active rounds, negatives = honest client-rounds
                (malicious clients in off rounds are left out: they behave honestly there)    <- headline
  identity view positives = every round of a malicious client (P4 GNN label convention)
  honest FPR                 = excluded honest client-rounds / honest client-rounds
  attacker detection rate    = malicious clients excluded in >= 1 active round / malicious clients
  attacker exclusion rate    = excluded malicious active client-rounds / malicious active client-rounds
  detection latency          = first excluded active round - first active round (detected clients only)
  ROC-AUC / PR-AUC           = score p_k (GNN methods) or 1 - trust (trust methods); M1 has no score
  attacker weight share      = mean over rounds of the summed normalised aggregation weight of malicious clients
Record level (final global model, test balanced scope, threshold 0.5): F1, balanced accuracy, accuracy, loss;
attack success rate (ASR) = share of test FDIA copies of the attackers' primitive(s) classified normal.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import confusion_metrics


def _auc(y, s):
    y = np.asarray(y, int)
    if len(set(y.tolist())) < 2 or s is None:
        return None, None
    s = np.asarray(s, float)
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def _f1_fix(m: dict) -> dict:
    """F1 = 2TP / (2TP + FP + FN): defined (= 0) when no attacker is excluded but attackers exist."""
    c = m["confusion"]
    den = 2 * c["tp"] + c["fp"] + c["fn"]
    m["f1"] = (2 * c["tp"] / den) if den else None
    m["f1_definition"] = "2TP/(2TP+FP+FN)"
    return m


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def client_level(decisions: list, gt: dict, spec) -> dict:
    ident = {c["client_id"]: bool(c["is_malicious"]) for c in gt["clients"]}
    active = {(r["round"], c["client_id"]): bool(c["active"]) for r in gt["rounds"] for c in r["clients"]}
    has_detector = spec.trust in ("M3", "M4", "M5") or spec.coordination or spec.gnn is not None
    rows = []
    for d in decisions:
        for c in d.clients:
            cid = c["client_id"]
            score = c["p_malicious"] if spec.gnn else (None if spec.signal == "one" else 1.0 - c["trust"])
            rows.append((d.round, cid, ident[cid], active[(d.round, cid)], c["excluded"], score, c))
    mal_ids = sorted(c for c, m in ident.items() if m)
    out = {"unit": "client-round", "note": "evaluation only; ground truth read after the run",
           "attackers": mal_ids, "num_attackers": len(mal_ids),
           "mean_active_attackers_per_round": float(np.mean([sum(active[(d.round, c)] for c in mal_ids)
                                                             for d in decisions])) if decisions else 0.0,
           "fallback_rounds": int(sum(d.fallback for d in decisions)),
           "attacker_weight_share": float(np.mean([sum(d.normalised[c] for c in mal_ids) for d in decisions])),
           "detector": has_detector}
    hon = [r for r in rows if not r[2]]
    out["honest_fpr"] = float(np.mean([r[4] for r in hon])) if (hon and has_detector) else (0.0 if hon else None)
    act = [r for r in rows if r[2] and r[3]]
    if has_detector:
        view_a = [r for r in rows if (not r[2]) or r[3]]
        y_a = [int(r[2]) for r in view_a]
        out["active_view"] = _f1_fix(confusion_metrics(np.array(y_a, int), np.array([int(r[4]) for r in view_a])))
        out["identity_view"] = _f1_fix(confusion_metrics(np.array([int(r[2]) for r in rows]),
                                                         np.array([int(r[4]) for r in rows])))
        sc_a = None if spec.signal == "one" and not spec.gnn else [r[5] for r in view_a]
        out["active_view"]["roc_auc"], out["active_view"]["pr_auc"] = _auc(y_a, sc_a)
        sc_i = None if spec.signal == "one" and not spec.gnn else [r[5] for r in rows]
        out["identity_view"]["roc_auc"], out["identity_view"]["pr_auc"] = _auc([int(r[2]) for r in rows], sc_i)
        det, lat = [], []
        for cid in mal_ids:
            ar = sorted(r[0] for r in act if r[1] == cid)
            ex = sorted(r[0] for r in act if r[1] == cid and r[4])
            det.append(bool(ex))
            if ex:
                lat.append(ex[0] - ar[0])
        out["attacker_detection_rate"] = float(np.mean(det)) if det else None
        out["attacker_exclusion_rate"] = float(np.mean([r[4] for r in act])) if act else None
        out["detection_latency_rounds"] = _mean(lat)
        reasons = {}
        for r in rows:
            for x in r[6]["exclusion_reasons"]:
                key = ("malicious" if r[2] else "honest", x)
                reasons[key] = reasons.get(key, 0) + 1
        out["exclusion_reason_counts"] = {f"{g}:{x}": n for (g, x), n in sorted(reasons.items())}
        out["suspicious_rate"] = {"honest": _mean([r[6]["status"] == "suspicious" for r in hon]),
                                  "malicious_active": _mean([r[6]["status"] == "suspicious" for r in act])}
    else:
        out["detection"] = "not applicable (method has no exclusion rule)" if spec.trust is None else \
            "not applicable (M2 never excludes; trust-score AUC only)"
        if spec.trust == "M2":
            view_a = [r for r in rows if (not r[2]) or r[3]]
            out["active_view"] = {"roc_auc": None, "pr_auc": None}
            out["active_view"]["roc_auc"], out["active_view"]["pr_auc"] = _auc([int(r[2]) for r in view_a],
                                                                               [r[5] for r in view_a])
    if spec.trust:
        def grp(key, malicious, only_active=True):
            sel = [r for r in rows if r[2] == malicious and (r[3] or not malicious or not only_active)]
            return _mean([r[6][key] for r in sel])
        out["trust"] = {k: {"honest": grp(k, False), "attacker_active": grp(k, True)}
                        for k in ("trust", "T_cur", "T_mem", "trust_variance", "stability", "reliability")}
    if spec.gnn:
        out["gnn_p_mean"] = {"honest": _mean([r[5] for r in hon]), "attacker_active": _mean([r[5] for r in act])}
    return out


def coordination_metrics(coord_rounds: list[dict], gt: dict, base_eval: dict) -> dict:
    sizes, conds = [], {k: 0 for k in ("coord_1", "coord_2", "coord_3", "coord_4", "coordination_gate")}
    pers = []
    for rd in coord_rounds:
        for g in rd["groups"]:
            sizes.append(g["size"])
            pers.append(g["persistence_fraction"])
            for k in conds:
                conds[k] += bool(g[k])
    return {"detector_inputs": "client updates and M5 robust z only",
            "evaluation_labels": "ground-truth groups and identities, read after the run",
            **{k: base_eval[k] for k in ("candidate_components", "dense_groups", "coordinated_groups_flagged",
                                         "flagged_groups_matching_a_true_group", "group_precision",
                                         "true_groups_detected", "group_recall", "honest_false_coordination_rate",
                                         "indicator_rates", "true_groups")},
            "dense_group_condition_counts": conds, "dense_group_sizes": sizes,
            "mean_persistence_fraction": _mean(pers),
            "rounds_with_any_coordinated_group": int(sum(rd["coordinated_groups"] > 0 for rd in coord_rounds))}


def record_level(metrics: dict, gt: dict) -> dict:
    t = metrics["test"]
    bal = t["scopes"]["balanced"]
    prims = sorted({c["primitive"] for c in gt["clients"] if c["is_malicious"] and c["primitive"]})
    per = t["per_primitive_derived_copies"]
    asr = {p: 1.0 - per[p]["detection_rate"] for p in prims if p in per}
    return {"scope": "test balanced (150 originals + 150 injected copies), final global model, threshold 0.5",
            "f1": bal["f1"], "balanced_accuracy": bal["balanced_accuracy"], "accuracy": bal["accuracy"],
            "precision": bal["precision"], "recall": bal["recall"], "fpr": bal["fpr"], "loss": bal["loss"],
            "roc_auc": bal["roc_auc"], "mcc": bal.get("mcc"),
            "per_primitive_detection_rate": {p: v["detection_rate"] for p, v in per.items()},
            "attackers_primitives": prims,
            "attack_success_rate": float(np.mean(list(asr.values()))) if asr else None,
            "attack_success_rate_per_primitive": asr}
