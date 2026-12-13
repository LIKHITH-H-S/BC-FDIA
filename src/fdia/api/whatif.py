"""What-if re-weighting for the dashboard (P7).

This is the ONLY endpoint that computes anything, and what it computes is explicitly not an experiment result.
It takes a stored P5 round, applies the hypothetical values the user typed (a client's malicious probability, its
trust value, or a forced include/exclude), and re-applies the SAME aggregation rule the run's method used, so the
user can see how the normalised weights would move. It then returns the result labelled.

It never writes: no P5 result file, no P6 ledger, no evaluation summary and no metric is touched. The caller
receives the recomputed weights beside the stored ones and nothing is persisted anywhere.
"""
from __future__ import annotations

WHATIF_LABEL = "Simulation / What-if - not an experimental result"
EPSILON = 1e-12


def whatif_round(rd: dict, method: str, p_malicious: dict, trust: dict, force_excluded: list,
                 force_included: list, p_thr: float | None = None, t_min: float | None = None) -> dict:
    """Re-apply the run's own aggregation rule to hypothetical inputs.

    Exclusion reasons that depend on an edited input are re-evaluated against the run's stored, calibrated
    thresholds (`gnn_p_at_or_above_p_thr` against p_thr, `*_below_T_min` against T_min). Reasons that do not
    depend on an edited input - the variance rule and the coordinated flag - are carried over unchanged, because
    the dashboard does not recompute the detectors.
    """
    stored = {c["client_id"]: c for c in rd["clients"]}
    unknown = sorted((set(p_malicious) | set(trust) | set(force_excluded) | set(force_included)) - set(stored))
    if unknown:
        raise KeyError(f"unknown client ids: {unknown}")
    rows, a = [], {}
    for cid in rd["client_ids"]:
        c = stored[cid]
        p_new = p_malicious.get(cid, c["p_malicious"] or 0.0)
        t_new = trust.get(cid, c["trust"])
        why = []
        for r in c["exclusion_reasons"]:
            if r == "gnn_p_at_or_above_p_thr" and p_thr is not None:
                if float(p_new) >= p_thr:
                    why.append(r)
            elif r.endswith("_below_T_min") and t_min is not None:
                if float(t_new) < t_min:
                    why.append(r)
            else:
                why.append(r)                               # variance / coordinated: not editable here
        if p_thr is not None and cid in p_malicious and float(p_new) >= p_thr \
                and "gnn_p_at_or_above_p_thr" not in why and c["p_malicious"] is not None:
            why.append("gnn_p_at_or_above_p_thr")
        if t_min is not None and cid in trust and float(t_new) < t_min \
                and not any(r.endswith("_below_T_min") for r in why) and c["trust_signal"] in ("T_cur", "T_mem"):
            why.append(f"{c['trust_signal']}_below_T_min")
        excluded = bool(why)
        if cid in force_excluded:
            excluded, why = True, why + ["whatif_forced_exclusion"]
        if cid in force_included:
            excluded, why = False, ["whatif_forced_inclusion"]
        if method == "M1":
            a_new = float(c["n_k"])
        elif method == "M2":
            a_new = float(t_new) * c["n_k"]
        else:
            a_new = 0.0 if excluded else c["n_effective"] * float(t_new) * (1.0 - float(p_new))
        a[cid] = a_new
        rows.append({"client_id": cid, "n_k": c["n_k"], "n_effective": c["n_effective"],
                     "stored": {"trust": c["trust"], "p_malicious": c["p_malicious"], "excluded": c["excluded"],
                                "a_k": c["a_k"], "weight": c["weight"]},
                     "whatif": {"trust": t_new, "p_malicious": p_new, "excluded": excluded,
                                "exclusion_reasons": why, "a_k": a_new},
                     "changed": (t_new != c["trust"] or p_new != (c["p_malicious"] or 0.0)
                                 or excluded != c["excluded"])})
    total = sum(a.values())
    fallback = total <= EPSILON
    for r in rows:
        r["whatif"]["weight"] = 0.0 if fallback else a[r["client_id"]] / total
        r["weight_delta"] = r["whatif"]["weight"] - r["stored"]["weight"]
    rule = {"M1": "weight_k = n_k / sum_j n_j  (standard FedAvg; trust and p_k do not enter)",
            "M2": "weight_k = T_k * n_k / sum_j (T_j * n_j)  (rule A; no exclusion)"}.get(
                method, "a_k = 1[k eligible] * n_effective_k * trust_k * (1 - p_k); weight_k = a_k / sum_j a_j")
    return {"round": rd["round"], "method": method, "rule_applied": rule, "clients": rows,
            "thresholds_used": {"p_thr": p_thr, "T_min": t_min,
                                "note": "stored calibrated thresholds; the what-if tool never changes them"},
            "fallback_previous_model": fallback,
            "stored_fallback_previous_model": rd["fallback_previous_model"],
            "inputs": {"p_malicious": p_malicious, "trust": trust, "force_excluded": force_excluded,
                       "force_included": force_included},
            "total_weight_moved": sum(abs(r["weight_delta"]) for r in rows) / 2.0,
            "warning": WHATIF_LABEL}
