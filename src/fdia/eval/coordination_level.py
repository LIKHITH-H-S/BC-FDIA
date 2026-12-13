"""Evaluation of coordination output against ground truth (evaluation only, after the run).

Unit: client-rounds for indicators and M6 exclusions; group-rounds for groups. A flagged group matches a true
coordinated group when their member Jaccard index is >= 0.5. Record-level metrics are not mixed in.
"""
from __future__ import annotations

import numpy as np

from .metrics import confusion_metrics


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def candidate_group_eval(rounds: list[dict], true_groups: list[set], pi: float, min_round: int) -> dict:
    """Score pi on candidate dense groups only (unit: candidate group-round, rounds >= min_round).
    A candidate is 'true' when its members match a true coordinated group with Jaccard >= 0.5."""
    tp = fp = fn = tn = 0
    for rd in rounds:
        if rd["round"] < min_round:
            continue
        for gr in rd["groups"]:
            truth = any(_jaccard(set(gr["members"]), tg) >= 0.5 for tg in true_groups)
            pred = bool(gr["coord_1"] and gr["coord_2"] and gr["persistence_fraction"] >= pi - 1e-12
                        and gr["coord_4"] and gr["coordination_gate"])
            tp += truth and pred; fp += (not truth) and pred; fn += truth and not pred; tn += (not truth) and not pred
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"candidate_group_rounds": tp + fp + fn + tn, "true_candidate_rounds": tp + fn,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "false_coordination_rate": fp / (fp + tn) if fp + tn else 0.0}


def evaluate_coordination(ground_truth: dict, rounds: list[dict], pi: float | None = None) -> dict:
    ident = {c["client_id"]: bool(c["is_malicious"]) for c in ground_truth["clients"]}
    true_groups = [set(g["members"]) for g in ground_truth.get("groups", [])]
    m5x, y, coord, excl, cond = [], [], [], [], {k: {"honest": [], "malicious": []} for k in
                                         ("coord_1", "coord_2", "coord_3", "coord_4", "gate")}
    flagged = matched = dense = cands = 0
    detected_true = set()
    for rd in rounds:
        cands += rd["candidate_components"]
        dense += rd["dense_groups"]
        for gr in rd["groups"]:
            is_coord = gr["coordinated"] if pi is None else (
                gr["coord_1"] and gr["coord_2"] and gr["persistence_fraction"] >= pi - 1e-12 and gr["coord_4"]
                and gr["coordination_gate"])
            if is_coord:
                flagged += 1
                hits = [i for i, tg in enumerate(true_groups) if _jaccard(set(gr["members"]), tg) >= 0.5]
                matched += bool(hits)
                detected_true.update(hits)
        for cid, ind in rd["client_indicators"].items():
            mal = ident[cid]
            c_flag = ind["coordinated"] if pi is None else bool(ind["group_id"] and _group_flag(rd, ind["group_id"], pi))
            y.append(mal); coord.append(c_flag); m5x.append(bool(ind.get("m5_excluded")))
            excl.append(bool(ind.get("m5_excluded")) or c_flag)
            for k in cond:
                cond[k]["malicious" if mal else "honest"].append(bool(ind[k]))
    y = np.array(y, int)
    out = {"unit": "client-round (indicators) and group-round (groups)", "note": "evaluation only",
           "true_groups": [sorted(g) for g in true_groups], "candidate_components": cands, "dense_groups": dense,
           "coordinated_groups_flagged": flagged, "flagged_groups_matching_a_true_group": matched,
           "group_precision": matched / flagged if flagged else None,
           "true_groups_detected": len(detected_true),
           "group_recall": len(detected_true) / len(true_groups) if true_groups else None,
           "coordinated_flag_vs_identity": confusion_metrics(y, np.array(coord, int)),
           "m6_exclusion_vs_identity": confusion_metrics(y, np.array(excl, int)),
           "honest_false_coordination_rate": float(np.mean([c for c, m in zip(coord, y) if not m])) if (y == 0).any() else None,
           "honest_false_exclusion_rate_m6": float(np.mean([e for e, m in zip(excl, y) if not m])) if (y == 0).any() else None,
           "exclusion_attribution": _attribution(y, m5x, coord),
           "indicator_rates": {k: {g: (float(np.mean(v)) if v else None) for g, v in d.items()} for k, d in cond.items()}}
    return out


def _group_flag(rd: dict, gid: str, pi: float) -> bool:
    gr = next(g for g in rd["groups"] if g["group_id"] == gid)
    return bool(gr["coord_1"] and gr["coord_2"] and gr["persistence_fraction"] >= pi - 1e-12 and gr["coord_4"]
                and gr["coordination_gate"])


def _attribution(y, m5x, coord) -> dict:
    """Client-round counts: M5 trust exclusions vs M6 coordination exclusions, split by attacker/honest."""
    out = {}
    for name, sel in (("malicious", [bool(v) for v in y]), ("honest", [not bool(v) for v in y])):
        rows = [(a, b) for a, b, s in zip(m5x, coord, sel) if s]
        out[name] = {"client_rounds": len(rows),
                     "m5_trust_excluded": sum(a for a, _ in rows),
                     "m6_coordination_flagged": sum(b for _, b in rows),
                     "m6_coordination_only": sum(b and not a for a, b in rows),
                     "m6_total_excluded": sum(a or b for a, b in rows)}
    return out
