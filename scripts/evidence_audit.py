"""Step 11 - evidence / ablation audit. Read-only.

Computes the contrasts the FINAL frozen architecture actually supports, catalogues every stored
experiment artifact with the architecture version of each of its components, and writes the evidence
matrix. No experiment is run and no artifact is modified.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fdia.analysis import matrix_analysis as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/p17/analysis"

FINAL = {
    "trust": "voltage trust, T_k = 1/(1+D_k), D_k = mean|V_i - 230| over the client's own local "
             "training records (Step 1)",
    "similarity": "5-round rolling pairwise cosine over dW (Step 2)",
    "graph": "dynamic weighted client graph, eligibility >= 0.30 inclusive, per-source "
             "top-K = min(4, K-1) (Step 3)",
    "gnn": "client-level 2-layer edge-weighted GCN on exactly 3 node features "
           "[T_k, ||dW_k||2, recent_similarity_k] (Step 4)",
    "aggregation": "S_k = T_k (1 - P_k), alpha_k = S_k / sum_j S_j; no n_k, no cap, no hard "
                   "exclusion (Step 5)",
}

SUPERSEDED = {
    "trust": "update-deviation trust 1/(1+d) on the median update distance, with robust z/MAD, "
             "trust memory (alpha = 0.7), trust variance, stability and reliability, and "
             "threshold-based exclusion",
    "similarity": "cosine inside the coordination detector, with no rolling window",
    "graph": "fixed `similarity > 0.8`, or `median + kappa * MAD`, inside the coordination detector",
    "gnn": "12-feature GNN (G8 on P3 indicators, or G7 with the coordination features zeroed)",
    "aggregation": "a_k = 1[k in S] * min(n_k, 2 * median_j n_j) * trust_k * (1 - p_k), "
                   "normalised over the surviving set S, with hard exclusion and a weight cap",
}


def contrast(primary: list[dict], a: str, b: str) -> dict:
    """Paired contrast of two of the final four methods over the 276 primary configurations."""
    out = {"treatment": a, "control": b, "n_configurations": len(primary)}
    for k in A.METRICS:
        da = np.array([A.metric(r, a, k) for r in primary])
        db = np.array([A.metric(r, b, k) for r in primary])
        d = da - db
        out[k] = {
            "mean_difference": float(d.mean()), "median_difference": float(np.median(d)),
            "std": float(d.std(ddof=1)),
            "better_pct": 100.0 * float(np.mean(d > 0)),
            "tied_pct": 100.0 * float(np.mean(d == 0)),
            "worse_pct": 100.0 * float(np.mean(d < 0)),
            "cliffs_delta": float((np.sum(d > 0) - np.sum(d < 0)) / d.size),
            "wilcoxon_p": (float(stats.wilcoxon(da, db, zero_method="pratt").pvalue)
                           if np.any(d != 0) else None)}
    return out


def cell_vector(primary: list[dict], method: str, k: str) -> np.ndarray:
    g: dict = {}
    for r in primary:
        key = (r["scenario"], r["attacker_fraction"], r["client_count"], r["partition"])
        g.setdefault(key, []).append(A.metric(r, method, k))
    return np.array([float(np.mean(v)) for _, v in sorted(g.items(), key=lambda kv: str(kv[0]))])


def cell_ci(primary: list[dict], a: str, b: str, k: str = "f1") -> dict:
    """Mean paired difference with a 95% interval over the 92 cells (three seeds collapsed)."""
    d = cell_vector(primary, a, k) - cell_vector(primary, b, k)
    n = d.size
    se = float(d.std(ddof=1) / np.sqrt(n))
    t = float(stats.t.ppf(0.975, n - 1))
    lo, hi = float(d.mean() - t * se), float(d.mean() + t * se)
    return {"units": int(n), "metric": k, "mean_difference": float(d.mean()),
            "ci95": [lo, hi], "largest_absolute_bound": float(max(abs(lo), abs(hi))),
            "wilcoxon_p": float(stats.wilcoxon(d).pvalue),
            "caveat": "the 92 cells share one 1,000-record dataset and one fixed 150-record test "
                      "split, so this interval is narrower than a truly independent sample would "
                      "give; it is a descriptive bound, not a pre-registered equivalence test"}


def main() -> int:
    runs = A.load(ROOT)
    primary, degenerate = A.split(runs)

    contrasts = {
        "trust_only_vs_fedavg": contrast(primary, "fedavg_trust", "fedavg"),
        "proposed_vs_trust_only": contrast(primary, "proposed", "fedavg_trust"),
        "proposed_vs_fedavg": contrast(primary, "proposed", "fedavg"),
        "proposed_vs_centralized": contrast(primary, "proposed", "centralized"),
    }
    cis = {k: cell_ci(primary, v["treatment"], v["control"]) for k, v in contrasts.items()}
    # The two steps of the ladder decompose the total exactly, because means are linear.
    total = contrasts["proposed_vs_fedavg"]["f1"]["mean_difference"]
    step1 = contrasts["trust_only_vs_fedavg"]["f1"]["mean_difference"]
    step2 = contrasts["proposed_vs_trust_only"]["f1"]["mean_difference"]

    doc = {
        "schema": "fdia-p17-evidence-audit-v1",
        "kind": "evidence and ablation audit of the frozen 312-configuration experiment",
        "read_only": "no experiment was run; no artifact was modified",
        "final_architecture": FINAL,
        "superseded_components": SUPERSEDED,
        "what_the_four_methods_wire": {
            "centralized": {"federated": False, "trust": None, "similarity": None, "graph": None,
                            "gnn": None, "aggregation": "none (one model on the pooled client data)"},
            "fedavg": {"federated": True, "trust": None, "similarity": None, "graph": None,
                       "gnn": None, "aggregation": "alpha_k = n_k / sum_j n_j",
                       "note": "no decider is constructed at all, so no trust, graph, GNN or "
                               "exclusion can touch it"},
            "fedavg_trust": {"federated": True, "trust": FINAL["trust"], "similarity": None,
                             "graph": None, "gnn": None,
                             "aggregation": "alpha_k = T_k / sum_j T_j",
                             "note": "voltage_trust=True, rolling_similarity=False, "
                                     "client_gnn=False, trust_only=True"},
            "proposed": {"federated": True, **{k: FINAL[k] for k in
                                               ("trust", "similarity", "graph", "gnn",
                                                "aggregation")},
                         "note": "voltage_trust=True, rolling_similarity=True, client_gnn=True"},
        },
        "valid_ablation_steps": {
            "step_1_voltage_trust": {
                "contrast": "fedavg_trust - fedavg",
                "isolates": "voltage trust as the aggregation weight, against sample-count "
                            "weighting",
                "confound": "the signal and the rule change together; a client cannot be weighted "
                            "by trust without trust existing, so this is the smallest step the "
                            "architecture admits, not a pure signal swap",
                "result": contrasts["trust_only_vs_fedavg"]["f1"],
                "cell_level": cis["trust_only_vs_fedavg"]},
            "step_2_detection_subsystem": {
                "contrast": "proposed - fedavg_trust",
                "isolates": "the rolling cosine, the dynamic graph, the 3-feature GNN and the "
                            "(1 - P_k) factor, AS ONE BUNDLE",
                "confound": "four components move together; nothing in the frozen experiment "
                            "separates them",
                "result": contrasts["proposed_vs_trust_only"]["f1"],
                "cell_level": cis["proposed_vs_trust_only"]},
            "decomposition_of_the_total": {
                "proposed_minus_fedavg_f1": total,
                "attributable_to_step_1_voltage_trust": step1,
                "attributable_to_step_2_detection_bundle": step2,
                "sums_exactly": bool(abs(step1 + step2 - total) < 1e-12),
                "share_step_1_pct": 100.0 * step1 / total,
                "share_step_2_pct": 100.0 * step2 / total,
                "note": "the two steps add to the total exactly because the mean is linear; this "
                        "is arithmetic, not an interaction analysis, and it does not show that the "
                        "components are independent"},
        },
        "not_isolated_by_any_valid_experiment": [
            "the 5-round rolling cosine on its own (no run uses the final graph and GNN with a "
            "single-round or differently-windowed similarity)",
            "the dynamic graph on its own (no run varies the 0.30 eligibility threshold or the "
            "top-K = min(4, K-1) rule inside the final architecture)",
            "the 3-feature GNN on its own (no run replaces P_k with a constant, a random value or "
            "a non-graph classifier while keeping everything else)",
            "the aggregation rule separately from the signals it consumes",
            "any leave-one-component-out variant of the FINAL architecture",
        ],
        "contrasts": contrasts,
        "cell_level_intervals": cis,
        "equivalence_bound_vs_centralized": cis["proposed_vs_centralized"],
    }
    (OUT / "evidence_audit.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc["valid_ablation_steps"][k].get("result", {}).get("mean_difference")
                      for k in ("step_1_voltage_trust", "step_2_detection_subsystem")}, indent=1))
    print("decomposition:", json.dumps(doc["valid_ablation_steps"]["decomposition_of_the_total"],
                                       indent=1))
    print(f"wrote {OUT / 'evidence_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
