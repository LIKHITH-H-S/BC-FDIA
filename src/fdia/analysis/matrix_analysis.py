"""Analysis of the completed 312-configuration experiment matrix.

Read-only. Nothing here writes to a run file, reruns an experiment, or changes a definition. Every
number is derived from the stored artifacts under `results/p17/matrix/`.

Two deliberate restraints:

* Confusion matrices are never averaged. Where a pooled count is reported it is an explicit sum over
  configurations (micro-averaging), labelled as such, and it is kept beside -- never in place of --
  the macro means over configurations.
* The 36 attacker-majority configurations are excluded from every primary figure and analysed only
  under the stress heading.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

OUT_DIR = "results/p17/matrix"
METHOD_ORDER = ("centralized", "fedavg", "fedavg_trust", "proposed")
LABELS = {"centralized": "Centralized MLP", "fedavg": "Standard FedAvg",
          "fedavg_trust": "FedAvg + Trust", "proposed": "Full Proposed"}
METRICS = ("accuracy", "precision", "recall", "f1")
#: The class-balanced test scope is the primary one: 150 original + 150 derived attack records, so
#: accuracy is interpretable. `full` (600) is carried as a robustness check.
PRIMARY_SCOPE = "balanced"
SCOPES = ("balanced", "full", "original", "derived_attack")


# ---------------------------------------------------------------------------- loading
def load(root: Path) -> list[dict]:
    runs = []
    for p in sorted((root / OUT_DIR / "runs").glob("*.json")):
        doc = json.loads(p.read_text())
        if doc.get("complete") is True:
            runs.append(doc)
    assert len(runs) == 312, f"expected 312 completed runs, found {len(runs)}"
    return runs


def split(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    primary = [r for r in runs if r.get("degenerate_configuration") is not True]
    degenerate = [r for r in runs if r.get("degenerate_configuration") is True]
    assert len(primary) == 276 and len(degenerate) == 36
    # The primary scope must be fully defined, so no analysis below silently reads a null as zero.
    for r in runs:
        for m in METHOD_ORDER:
            for k in METRICS:
                assert metric(r, m, k) is not None, (r["experiment_id"], m, k)
    return primary, degenerate


def metric(run: dict, method: str, name: str, scope: str = PRIMARY_SCOPE) -> float | None:
    """One stored metric. `None` where the scope leaves it undefined.

    The `original` scope holds only the 150 held-out clean records, so it contains no positives:
    recall and F1 are undefined there, and the artifact stores null rather than a zero. Those nulls
    are carried through as `None` and counted, never silently read as 0.0.
    """
    v = run["methods"][method]["test"]["scopes"][scope][name]
    return None if v is None else float(v)


# ---------------------------------------------------------------------------- descriptive
def describe(values: list[float | None]) -> dict:
    present = [x for x in values if x is not None]
    undefined = len(values) - len(present)
    v = np.asarray(present, dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "undefined": undefined}
    out = {"undefined": undefined} if undefined else {}
    return {**out, "n": int(v.size), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()),
            "median": float(np.median(v))}


def per_method(runs: list[dict], scope: str = PRIMARY_SCOPE) -> dict:
    return {m: {k: describe([metric(r, m, k, scope) for r in runs]) for k in METRICS}
            for m in METHOD_ORDER}


def pooled_counts(runs: list[dict], scope: str = PRIMARY_SCOPE) -> dict:
    """Summed TP/FP/FN/TN and the micro metrics they imply. A sum, never an average.

    Micro metrics weight every test record equally and so answer a different question from the macro
    means above, which weight every configuration equally. Both are reported; neither replaces the
    other.
    """
    out = {}
    for m in METHOD_ORDER:
        c = defaultdict(int)
        for r in runs:
            for k, v in r["methods"][m]["test"]["scopes"][scope]["confusion"].items():
                c[k] += int(v)
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[m] = {"pooled_confusion_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                  "micro_accuracy": (tp + tn) / (tp + fp + fn + tn),
                  "micro_precision": prec, "micro_recall": rec,
                  "micro_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                  "note": "sum over configurations, not an average of confusion matrices"}
    return out


def analysis_a(primary: list[dict]) -> dict:
    by_seed = {}
    for seed in sorted({r["seed"] for r in primary}):
        rows = [r for r in primary if r["seed"] == seed]
        by_seed[seed] = {"configurations": len(rows), **{"methods": per_method(rows)}}
    return {
        "scope": PRIMARY_SCOPE,
        "scope_note": "balanced = 150 held-out original records + 150 derived attack records; "
                      "accuracy is interpretable because the classes are balanced",
        "configurations": len(primary),
        "methods": per_method(primary),
        "robustness_other_scopes": {s: per_method(primary, s) for s in SCOPES if s != PRIMARY_SCOPE},
        "pooled_counts": pooled_counts(primary),
        "by_seed": by_seed,
    }


# ---------------------------------------------------------------------------- paired
def cliffs_delta(diff: np.ndarray) -> float:
    """Proportion of configurations favouring Proposed minus the proportion against it.

    For paired differences this is the simple dominance measure: (#>0 - #<0) / n. It is bounded in
    [-1, 1] and makes no distributional assumption.
    """
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def paired(primary: list[dict], a: str, b: str, scope: str = PRIMARY_SCOPE) -> dict:
    """Paired comparison of method `a` against method `b` over the same configurations."""
    out = {}
    for k in METRICS:
        da = np.array([metric(r, a, k, scope) for r in primary])
        db = np.array([metric(r, b, k, scope) for r in primary])
        d = da - db
        n = d.size
        wins, ties, losses = int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))
        row = {"n": n, "mean_difference": float(d.mean()),
               "median_difference": float(np.median(d)),
               "std_difference": float(d.std(ddof=1)),
               "better_pct": 100.0 * wins / n, "tied_pct": 100.0 * ties / n,
               "worse_pct": 100.0 * losses / n,
               "better_n": wins, "tied_n": ties, "worse_n": losses,
               "cliffs_delta": cliffs_delta(d)}
        if wins + losses:
            res = stats.wilcoxon(da, db, zero_method="pratt", alternative="two-sided")
            row["wilcoxon_statistic"] = float(res.statistic)
            row["wilcoxon_p"] = float(res.pvalue)
            # Rank-biserial correlation: the standard effect size for the signed-rank test.
            nz = d[d != 0]
            ranks = stats.rankdata(np.abs(nz))
            rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
            row["rank_biserial_r"] = float(rb)
        else:
            row["wilcoxon_p"] = None
            row["note"] = "every configuration tied; no test applied"
        out[k] = row
    return out


def cell_means(runs: list[dict], method: str, name: str, scope: str = PRIMARY_SCOPE) -> dict:
    """Metric averaged over the three seeds of each (scenario, fraction, K, partition) cell."""
    groups = defaultdict(list)
    for r in runs:
        key = (r["scenario"], r["attacker_fraction"], r["client_count"], r["partition"])
        groups[key].append(metric(r, method, name, scope))
    return {k: float(np.mean(v)) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def paired_cell_level(primary: list[dict], a: str, b: str) -> dict:
    """The same comparison with the three seeds of a cell collapsed to one mean.

    The 276 configurations are not 276 independent samples: three of them differ only by seed, and
    all of them share one dataset and one fixed test split. Collapsing seeds gives 92 units, which
    removes the seed-level nesting (it does not remove the shared dataset).
    """
    out = {}
    for k in METRICS:
        ma, mb = cell_means(primary, a, k), cell_means(primary, b, k)
        keys = sorted(ma)
        da = np.array([ma[x] for x in keys])
        db = np.array([mb[x] for x in keys])
        d = da - db
        row = {"units": d.size, "mean_difference": float(d.mean()),
               "median_difference": float(np.median(d)),
               "better_pct": 100.0 * np.sum(d > 0) / d.size,
               "tied_pct": 100.0 * np.sum(d == 0) / d.size,
               "worse_pct": 100.0 * np.sum(d < 0) / d.size,
               "cliffs_delta": cliffs_delta(d)}
        if np.any(d != 0):
            row["wilcoxon_p"] = float(stats.wilcoxon(da, db, zero_method="pratt").pvalue)
        out[k] = row
    return out


def analysis_b(primary: list[dict]) -> dict:
    pairs = (("proposed", "fedavg"), ("proposed", "fedavg_trust"), ("proposed", "centralized"))
    return {
        "scope": PRIMARY_SCOPE,
        "test": "Wilcoxon signed-rank on paired differences (two-sided, zero_method='pratt')",
        "why_paired": "all four methods share one configuration: the same records, split, partition, "
                      "attack realisation, attacker ids and held-out test set, verified by a common "
                      "test-set digest, so only the aggregation rule differs",
        "assumptions_and_limits": [
            "the signed-rank test assumes paired observations and a symmetric distribution of "
            "differences; it does not assume normality",
            "the 276 configurations are NOT independent: three differ only by seed, and all 312 share "
            "one 1,000-record dataset and one fixed 150-record test split, so p-values are "
            "optimistic and are reported beside a cell-level version with the seeds collapsed",
            "metrics are bounded in [0, 1] and can tie exactly; ties are counted and kept in the "
            "ranking rather than dropped",
            "a p-value speaks to consistency of sign, not to the size of the difference; the mean and "
            "median differences are the practical quantities",
        ],
        "configuration_level": {f"{a}_minus_{b}": paired(primary, a, b) for a, b in pairs},
        "cell_level_seeds_collapsed": {f"{a}_minus_{b}": paired_cell_level(primary, a, b)
                                       for a, b in pairs},
    }


# ---------------------------------------------------------------------------- breakdowns
def grouped(runs: list[dict], key, scope: str = PRIMARY_SCOPE) -> dict:
    groups = defaultdict(list)
    for r in runs:
        groups[key(r)].append(r)
    out = {}
    for g, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        out[str(g)] = {"configurations": len(rows), "methods": per_method(rows, scope)}
    return out


def analysis_c(primary: list[dict]) -> dict:
    swept = ("B_independent", "D_on_off", "E_stealthy")
    return {
        "scope": PRIMARY_SCOPE,
        "by_scenario": grouped(primary, lambda r: r["scenario"]),
        "by_scenario_and_fraction": grouped(
            [r for r in primary if r["scenario"] in swept],
            lambda r: f"{r['scenario']}@{r['attacker_fraction']:.2f}"),
        "by_fraction_pooled_over_swept_scenarios": grouped(
            [r for r in primary if r["scenario"] in swept],
            lambda r: f"{r['attacker_fraction']:.2f}"),
        "pinned_scenarios": {s: PINNED[s] for s in ("A_single", "C_coordinated", "C_sub")},
    }


PINNED = {"A_single": "attacker count pinned at 1 by the scenario definition",
          "C_coordinated": "attacker count pinned at 4", "C_sub": "attacker count pinned at 3"}


def analysis_d(primary: list[dict]) -> dict:
    return {"scope": PRIMARY_SCOPE,
            "by_client_count": grouped(primary, lambda r: r["client_count"]),
            "by_client_count_and_method_f1_cells": {
                m: {str(k): describe([metric(r, m, "f1") for r in primary if r["client_count"] == k])
                    for k in (5, 10, 15, 20)} for m in METHOD_ORDER}}


def analysis_e(primary: list[dict]) -> dict:
    by = grouped(primary, lambda r: r["partition"])
    delta = {}
    for m in METHOD_ORDER:
        delta[m] = {k: by["non_iid"]["methods"][m][k]["mean"] - by["iid"]["methods"][m][k]["mean"]
                    for k in METRICS}
    # Paired within cell: the same (scenario, fraction, K, seed) under both partitions.
    paired_delta = {}
    for m in METHOD_ORDER:
        pairs = {}
        for r in primary:
            key = (r["scenario"], r["attacker_fraction"], r["client_count"], r["seed"])
            pairs.setdefault(key, {})[r["partition"]] = metric(r, m, "f1")
        d = np.array([v["non_iid"] - v["iid"] for v in pairs.values()
                      if "iid" in v and "non_iid" in v])
        paired_delta[m] = {"pairs": int(d.size), "mean_f1_change": float(d.mean()),
                           "median_f1_change": float(np.median(d)),
                           "std": float(d.std(ddof=1)),
                           "degraded_pct": 100.0 * float(np.sum(d < 0)) / d.size}
    return {"scope": PRIMARY_SCOPE, "by_partition": by,
            "non_iid_minus_iid_mean": delta,
            "paired_within_configuration_f1": paired_delta}


# ---------------------------------------------------------------------------- F: GNN
def gnn_rows(runs: list[dict]) -> list[dict]:
    out = []
    for r in runs:
        g = (r["methods"]["proposed"].get("gnn_client_level") or {})
        if g:
            out.append({"experiment_id": r["experiment_id"], "scenario": r["scenario"],
                        "attacker_fraction": r["attacker_fraction"],
                        "client_count": r["client_count"], "partition": r["partition"],
                        "seed": r["seed"], "attacker_count": r["attacker_count"],
                        "attacker_share": r["attacker_count"] / r["client_count"],
                        **{k: g[k] for k in METRICS},
                        "nodes": g["nodes"], "attackers": g["attackers"],
                        "confusion": g["confusion"], "p_thr": g["p_thr"]})
    return out


def gnn_describe(rows: list[dict]) -> dict:
    """Client-level summary over configurations.

    Where the detector flagged no client at all (tp = fp = 0) precision is 0/0 and F1 with it: the
    artifact stores null and this reports it as undefined rather than as zero. Those configurations
    are counted separately, and an F1 under the conventional `zero_division = 0` reading is reported
    beside the defined-only mean so neither convention hides the other.
    """
    silent = [r for r in rows if r["confusion"]["tp"] == 0 and r["confusion"]["fp"] == 0]
    f1_zero_convention = [0.0 if r["f1"] is None else r["f1"] for r in rows]
    return {"configurations": len(rows),
            **{k: describe([r[k] for r in rows]) for k in METRICS},
            "f1_with_zero_for_silent_detector": describe(f1_zero_convention),
            "silent_detector_configurations": len(silent),
            "silent_detector_pct": 100.0 * len(silent) / len(rows) if rows else None}


def gnn_grouped(rows: list[dict], key) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {str(g): gnn_describe(v) for g, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def analysis_f(primary: list[dict], degenerate: list[dict]) -> dict:
    p, d = gnn_rows(primary), gnn_rows(degenerate)
    swept = ("B_independent", "D_on_off", "E_stealthy")
    collapse = [r for r in d if r["f1"] == 0.0]
    allr = p + d
    share = np.array([r["attacker_share"] for r in allr], dtype=np.float64)
    # The association is computed under the zero convention so that the silent-detector
    # configurations are included rather than quietly dropped; this is stated in the output.
    f1 = np.array([0.0 if r["f1"] is None else r["f1"] for r in allr], dtype=np.float64)
    rho, rho_p = stats.spearmanr(share, f1)
    return {
        "level": "client", "unit": "client-round",
        "separation_note": "these are client-level maliciousness metrics over client-rounds; they are "
                           "never combined with the record-level FDIA metrics and no other method "
                           "produces them",
        "primary": {
            "overall": gnn_describe(p),
            "by_scenario": gnn_grouped(p, lambda r: r["scenario"]),
            "by_attacker_fraction": gnn_grouped([r for r in p if r["scenario"] in swept],
                                                lambda r: f"{r['attacker_fraction']:.2f}"),
            "by_client_count": gnn_grouped(p, lambda r: r["client_count"]),
            "by_partition": gnn_grouped(p, lambda r: r["partition"]),
            "by_attacker_share_band": gnn_grouped(
                p, lambda r: f"<={int(round(r['attacker_share'] * 100)):02d}%"),
        },
        "degenerate_stress_analysis": {
            "overall": gnn_describe(d),
            "by_scenario": gnn_grouped(d, lambda r: r["scenario"]),
            "by_client_count": gnn_grouped(d, lambda r: r["client_count"]),
            "by_partition": gnn_grouped(d, lambda r: r["partition"]),
            "complete_collapse_f1_zero": {"configurations": len(collapse), "of": len(d),
                                          "experiment_ids": [r["experiment_id"] for r in collapse]},
            "recall_zero": sum(1 for r in d if r["recall"] == 0.0),
        },
        "attacker_share_vs_f1": {
            "spearman_rho": float(rho), "p": float(rho_p), "n": int(share.size),
            "convention": "F1 read as 0 where the detector flagged no client, so no configuration "
                          "is dropped from the association",
            "caveat": "a monotone association across configurations; the attacker share is a design "
                      "dimension of the matrix, not a randomised treatment, and correlation here is "
                      "not a causal claim"},
    }


# ---------------------------------------------------------------------------- G: trust / weights
def analysis_g(primary: list[dict], degenerate: list[dict]) -> dict:
    def collect(runs):
        acc = {"attacker": defaultdict(list), "honest": defaultdict(list)}
        corr = {"T_vs_S": [], "P_vs_S": [], "S_vs_alpha": []}
        zero_alpha = {"attacker": 0, "honest": 0}
        counts = {"attacker": 0, "honest": 0}
        for r in runs:
            attackers = set(r["attacker_ids"] or ())
            for entry in r["methods"]["proposed"]["client_rounds"]:
                rows = entry["clients"]
                T = np.array([x["T"] for x in rows])
                P = np.array([x["p_malicious"] for x in rows])
                S = np.array([x["S_k"] for x in rows])
                A = np.array([x["alpha_k"] for x in rows])
                if np.std(T) > 0 and np.std(S) > 0:
                    corr["T_vs_S"].append(float(np.corrcoef(T, S)[0, 1]))
                if np.std(P) > 0 and np.std(S) > 0:
                    corr["P_vs_S"].append(float(np.corrcoef(P, S)[0, 1]))
                if np.std(S) > 0 and np.std(A) > 0:
                    corr["S_vs_alpha"].append(float(np.corrcoef(S, A)[0, 1]))
                for x in rows:
                    who = "attacker" if x["client_id"] in attackers else "honest"
                    counts[who] += 1
                    for f in ("T", "p_malicious", "S_k", "alpha_k"):
                        acc[who][f].append(x[f])
                    if x["alpha_k"] == 0.0:
                        zero_alpha[who] += 1
        return acc, corr, zero_alpha, counts

    def summarise(acc, corr, zero_alpha, counts):
        dist = {who: {f: describe(v) for f, v in sorted(acc[who].items())} for who in acc}
        out = {"client_rounds": counts, "distributions": dist,
               "within_round_correlations": {k: describe(v) for k, v in corr.items()},
               "zero_weight_client_rounds": zero_alpha,
               "zero_weight_pct": {who: (100.0 * zero_alpha[who] / counts[who]
                                         if counts[who] else None) for who in counts}}
        for f, label in (("T", "trust"), ("p_malicious", "malicious_probability"),
                         ("S_k", "S"), ("alpha_k", "weight")):
            h = np.array(acc["honest"][f])
            a = np.array(acc["attacker"][f])
            if h.size and a.size:
                pooled = np.sqrt(((h.size - 1) * h.var(ddof=1) + (a.size - 1) * a.var(ddof=1))
                                 / (h.size + a.size - 2))
                out.setdefault("honest_vs_attacker", {})[label] = {
                    "honest_mean": float(h.mean()), "attacker_mean": float(a.mean()),
                    "difference": float(h.mean() - a.mean()),
                    "cohens_d": float((h.mean() - a.mean()) / pooled) if pooled > 0 else None,
                    "mann_whitney_p": float(stats.mannwhitneyu(h, a,
                                                               alternative="two-sided").pvalue)}
        return out

    def auc(runs):
        """Threshold-free separation of P(malicious) between attacker and honest client-rounds.

        The area under the ROC curve, obtained from the Mann-Whitney U statistic:
        AUC = U / (n_attacker * n_honest). 0.5 is chance. This asks whether the GNN's score ranks
        attackers above honest clients at all, independently of the decision threshold the detector
        happens to use.
        """
        a, h = [], []
        for r in runs:
            attackers = set(r["attacker_ids"] or ())
            for entry in r["methods"]["proposed"]["client_rounds"]:
                for x in entry["clients"]:
                    (a if x["client_id"] in attackers else h).append(x["p_malicious"])
        a, h = np.asarray(a), np.asarray(h)
        u = stats.mannwhitneyu(a, h, alternative="greater")
        return {"auc": float(u.statistic / (a.size * h.size)), "p": float(u.pvalue),
                "attacker_client_rounds": int(a.size), "honest_client_rounds": int(h.size),
                "chance": 0.5}

    pa = summarise(*collect(primary))
    pa["p_malicious_roc_auc"] = auc(primary)
    da = summarise(*collect(degenerate))
    da["p_malicious_roc_auc"] = auc(degenerate)
    return {
        "source": "the stored Proposed client_rounds: 30 rounds x K clients per configuration",
        "identity_note": "S_k = T_k (1 - P_k) and alpha_k = S_k / sum_j S_j hold exactly in every "
                         "stored client-round; the correlations below describe how the recorded "
                         "quantities move together within a round and are not causal claims -- the "
                         "relationship between S and alpha is the normalisation itself, an identity, "
                         "not an empirical finding",
        "primary": pa, "degenerate_stress_analysis": da,
    }


# ---------------------------------------------------------------------------- H: graph
def analysis_h(primary: list[dict], degenerate: list[dict]) -> dict:
    def collect(runs):
        per_run = []
        weights = []
        for r in runs:
            attackers = set(r["attacker_ids"] or ())
            k = r["client_count"]
            degs, edges, isolated_a, isolated_h, cross, within_h = [], [], 0, 0, 0, 0
            a_deg, h_deg = [], []
            for entry in r["methods"]["proposed"]["graph_rounds"]:
                edges.append(len(entry["edges"]))
                for cid, dv in entry["degree"].items():
                    degs.append(dv)
                    (a_deg if cid in attackers else h_deg).append(dv)
                    if dv == 0:
                        if cid in attackers:
                            isolated_a += 1
                        else:
                            isolated_h += 1
                for e in entry["edges"]:
                    weights.append(e["weight"])
                    sa, ta = e["source"] in attackers, e["target"] in attackers
                    if sa != ta:
                        cross += 1
                    elif not sa:
                        within_h += 1
            possible = k * (k - 1) / 2
            per_run.append({
                "experiment_id": r["experiment_id"], "scenario": r["scenario"],
                "client_count": k, "partition": r["partition"],
                "attacker_fraction": r["attacker_fraction"],
                "top_k": max(0, min(4, k - 1)),
                "mean_degree": float(np.mean(degs)), "max_degree": int(np.max(degs)),
                "mean_edges": float(np.mean(edges)),
                "edge_density_of_possible_pairs": float(np.mean(edges)) / possible,
                "mean_attacker_degree": float(np.mean(a_deg)) if a_deg else None,
                "mean_honest_degree": float(np.mean(h_deg)) if h_deg else None,
                "isolated_attacker_rounds": isolated_a, "isolated_honest_rounds": isolated_h,
                "attacker_client_rounds": len(a_deg), "honest_client_rounds": len(h_deg),
                "cross_edges": cross, "honest_honest_edges": within_h})
        return per_run, np.asarray(weights)

    def summarise(per_run, w):
        a_iso = sum(r["isolated_attacker_rounds"] for r in per_run)
        a_tot = sum(r["attacker_client_rounds"] for r in per_run)
        h_iso = sum(r["isolated_honest_rounds"] for r in per_run)
        h_tot = sum(r["honest_client_rounds"] for r in per_run)
        edge_tot = sum(r["cross_edges"] + r["honest_honest_edges"] for r in per_run)
        return {
            "configurations": len(per_run),
            "mean_degree": describe([r["mean_degree"] for r in per_run]),
            "mean_edges_per_round": describe([r["mean_edges"] for r in per_run]),
            "edge_density_of_possible_pairs": describe(
                [r["edge_density_of_possible_pairs"] for r in per_run]),
            "max_degree_observed": int(max(r["max_degree"] for r in per_run)),
            "selected_edge_weights": {
                **describe(w.tolist()),
                "p05": float(np.percentile(w, 5)), "p25": float(np.percentile(w, 25)),
                "p75": float(np.percentile(w, 75)), "p95": float(np.percentile(w, 95)),
                "below_threshold": int(np.sum(w < 0.30)),
                "edges": int(w.size)},
            "isolation": {
                "attacker_client_rounds_with_degree_zero": a_iso,
                "attacker_client_rounds": a_tot,
                "attacker_isolated_pct": 100.0 * a_iso / a_tot if a_tot else None,
                "honest_client_rounds_with_degree_zero": h_iso,
                "honest_client_rounds": h_tot,
                "honest_isolated_pct": 100.0 * h_iso / h_tot if h_tot else None},
            "edge_composition": {
                "cross_honest_attacker_edges": sum(r["cross_edges"] for r in per_run),
                "honest_honest_edges": sum(r["honest_honest_edges"] for r in per_run),
                "attacker_attacker_edges": edge_tot and int(w.size) - edge_tot,
                "total_selected_edges": int(w.size)},
            "by_client_count": {str(k): {
                "top_k": max(0, min(4, k - 1)),
                "mean_degree": describe([r["mean_degree"] for r in per_run
                                         if r["client_count"] == k]),
                "mean_edges": describe([r["mean_edges"] for r in per_run
                                        if r["client_count"] == k]),
                "density": describe([r["edge_density_of_possible_pairs"] for r in per_run
                                     if r["client_count"] == k])}
                for k in sorted({r["client_count"] for r in per_run})},
            "by_scenario": {s: {"mean_degree": describe([r["mean_degree"] for r in per_run
                                                         if r["scenario"] == s]),
                                "attacker_degree": describe([r["mean_attacker_degree"]
                                                             for r in per_run
                                                             if r["scenario"] == s
                                                             and r["mean_attacker_degree"]
                                                             is not None])}
                            for s in sorted({r["scenario"] for r in per_run})},
            "by_partition": {p: {"mean_degree": describe([r["mean_degree"] for r in per_run
                                                          if r["partition"] == p]),
                                 "mean_edges": describe([r["mean_edges"] for r in per_run
                                                         if r["partition"] == p])}
                             for p in sorted({r["partition"] for r in per_run})},
            "honest_vs_attacker_degree": {
                "honest": describe([r["mean_honest_degree"] for r in per_run
                                    if r["mean_honest_degree"] is not None]),
                "attacker": describe([r["mean_attacker_degree"] for r in per_run
                                      if r["mean_attacker_degree"] is not None])},
        }

    p = summarise(*collect(primary))
    d = summarise(*collect(degenerate))
    return {
        "source": "the stored Proposed graph_rounds: 30 rounds per configuration",
        "what_is_stored": "each round stores the SELECTED undirected edges with their cosine weights, "
                          "the per-client degree, top_k and min_similarity. The set of pairs that "
                          "were eligible but not selected is not stored, so the count of eligible "
                          "edges and the full similarity distribution cannot be recovered from these "
                          "artifacts and are not reported",
        "threshold_evidence": "every stored edge weight is >= 0.30 by construction; the threshold's "
                              "visible effect is the clients left at degree zero, reported under "
                              "`isolation`",
        "top_k_note": "top_k bounds how many neighbours a client may SELECT; degree can exceed it "
                      "because the adjacency is the union of the selections and their transposes",
        "primary": p, "degenerate_stress_analysis": d,
    }


# ---------------------------------------------------------------------------- I: convergence
def analysis_i(primary: list[dict]) -> dict:
    out = {}
    for m in METHOD_ORDER:
        first, last, best, best_round, improved, curves = [], [], [], [], [], []
        for r in primary:
            rounds = r["methods"][m]["rounds"]
            acc = [x["validation"]["accuracy"] for x in rounds]
            first.append(acc[0])
            last.append(acc[-1])
            best.append(max(acc))
            best_round.append(int(np.argmax(acc)) + 1)
            improved.append(acc[-1] - acc[0])
            curves.append(acc)
        n_rounds = len({len(c) for c in curves})
        length = len(curves[0])
        mean_curve = np.mean(np.array([c for c in curves if len(c) == length]), axis=0)
        # Is the trend upward? Spearman of mean validation accuracy against round index.
        rho, p = stats.spearmanr(np.arange(1, length + 1), mean_curve)
        out[m] = {
            "unit": "epoch" if m == "centralized" else "federated round",
            "steps": length, "uniform_length": n_rounds == 1,
            "initial_validation_accuracy": describe(first),
            "final_validation_accuracy": describe(last),
            "best_validation_accuracy": describe(best),
            "round_of_best": describe([float(x) for x in best_round]),
            "final_minus_initial": describe(improved),
            "configurations_that_ended_above_their_start_pct":
                100.0 * sum(1 for x in improved if x > 0) / len(improved),
            "configurations_whose_best_was_the_last_step_pct":
                100.0 * sum(1 for x in best_round if x == length) / len(best_round),
            "mean_curve": [float(x) for x in mean_curve],
            "monotone_trend_spearman": {"rho": float(rho), "p": float(p)},
        }
    # Descriptive co-evolution for Proposed only: mean trust / P / weight spread by round.
    by_round = defaultdict(lambda: defaultdict(list))
    for r in primary:
        attackers = set(r["attacker_ids"] or ())
        for entry in r["methods"]["proposed"]["client_rounds"]:
            rows = entry["clients"]
            rd = entry["round"]
            by_round[rd]["mean_T"].append(float(np.mean([x["T"] for x in rows])))
            by_round[rd]["mean_P"].append(float(np.mean([x["p_malicious"] for x in rows])))
            a = [x for x in rows if x["client_id"] in attackers]
            h = [x for x in rows if x["client_id"] not in attackers]
            if a:
                by_round[rd]["attacker_mean_alpha"].append(float(np.mean([x["alpha_k"] for x in a])))
                by_round[rd]["attacker_mean_P"].append(
                    float(np.mean([x["p_malicious"] for x in a])))
            if h:
                by_round[rd]["honest_mean_alpha"].append(float(np.mean([x["alpha_k"] for x in h])))
    out["proposed_internal_trend_descriptive"] = {
        "note": "descriptive only: these are the recorded internals beside the validation curve, not "
                "an explanation of it",
        "rounds": [{"round": rd,
                    **{k: float(np.mean(v)) for k, v in sorted(by_round[rd].items())}}
                   for rd in sorted(by_round)],
    }
    return out


# ---------------------------------------------------------------------------- J: stress
def analysis_j(degenerate: list[dict]) -> dict:
    g = gnn_rows(degenerate)
    return {
        "label": "degenerate stress analysis",
        "definition": "attacker_count > client_count / 2 (degenerate_reason = 'attacker_majority')",
        "excluded_from": "every primary headline figure",
        "configurations": len(degenerate),
        "composition": {f"{r['scenario']}_K{r['client_count']}":
                        f"{r['attacker_count']}/{r['client_count']}"
                        for r in sorted(degenerate, key=lambda x: (x["scenario"],
                                                                   x["client_count"]))},
        "record_level": per_method(degenerate),
        "record_level_by_attacker_share": grouped(
            degenerate, lambda r: f"{r['attacker_count']}/{r['client_count']}"),
        "gnn_client_level": gnn_describe(g),
        "gnn_by_attacker_share": gnn_grouped(
            g, lambda r: f"{r['attacker_count']}/{r['client_count']}"),
        "pooled_counts": pooled_counts(degenerate),
    }


# ---------------------------------------------------------------------------- K: conclusion
def analysis_k(doc: dict, primary: list[dict]) -> dict:
    """The six research questions, answered from the computed numbers and nothing else.

    A verdict of "yes" requires the advantage to hold on three things at once: the mean paired
    difference, the median paired difference, and a majority of configurations. Where those three
    disagree the verdict is stated as mixed, and the disagreement is reported rather than resolved in
    the method's favour.
    """
    cfg = doc["B_pairwise"]["configuration_level"]
    cell = doc["B_pairwise"]["cell_level_seeds_collapsed"]

    def verdict(pair: str, k: str = "f1") -> dict:
        c, u = cfg[pair][k], cell[pair][k]
        consistent = (c["mean_difference"] > 0 and c["median_difference"] > 0
                      and c["better_pct"] > c["worse_pct"])
        against = (c["mean_difference"] < 0 and c["median_difference"] < 0
                   and c["worse_pct"] > c["better_pct"])
        return {"answer": "yes" if consistent else ("no" if against else "mixed"),
                "mean_difference": c["mean_difference"],
                "median_difference": c["median_difference"],
                "better_pct": c["better_pct"], "worse_pct": c["worse_pct"],
                "wilcoxon_p": c.get("wilcoxon_p"), "cliffs_delta": c["cliffs_delta"],
                "cell_level_mean_difference": u["mean_difference"],
                "cell_level_wilcoxon_p": u.get("wilcoxon_p")}

    # Q3: where Proposed exceeds BOTH federated baselines, and where it does not.
    by_scen = doc["C_scenario"]["by_scenario"]
    scen = {}
    for s, v in by_scen.items():
        p = v["methods"]["proposed"]["f1"]["mean"]
        fa = v["methods"]["fedavg"]["f1"]["mean"]
        ft = v["methods"]["fedavg_trust"]["f1"]["mean"]
        ce = v["methods"]["centralized"]["f1"]["mean"]
        scen[s] = {"proposed_f1": p, "vs_fedavg": p - fa, "vs_fedavg_trust": p - ft,
                   "vs_centralized": p - ce,
                   "beats_both_federated_baselines": bool(p > fa and p > ft),
                   "beats_all_three": bool(p > fa and p > ft and p > ce)}

    # Q4: sign of the advantage at each client count.
    by_k = doc["D_client_count"]["by_client_count"]
    k_rows = {}
    for kk, v in by_k.items():
        p = v["methods"]["proposed"]["f1"]["mean"]
        k_rows[kk] = {"proposed_f1": p,
                      "vs_fedavg": p - v["methods"]["fedavg"]["f1"]["mean"],
                      "vs_fedavg_trust": p - v["methods"]["fedavg_trust"]["f1"]["mean"],
                      "vs_centralized": p - v["methods"]["centralized"]["f1"]["mean"]}
    k_robust = all(r["vs_fedavg"] > 0 and r["vs_fedavg_trust"] > 0 for r in k_rows.values())

    # Q5: the same under each partition.
    by_p = doc["E_partition"]["by_partition"]
    p_rows = {}
    for pp, v in by_p.items():
        p = v["methods"]["proposed"]["f1"]["mean"]
        p_rows[pp] = {"proposed_f1": p,
                      "vs_fedavg": p - v["methods"]["fedavg"]["f1"]["mean"],
                      "vs_fedavg_trust": p - v["methods"]["fedavg_trust"]["f1"]["mean"],
                      "vs_centralized": p - v["methods"]["centralized"]["f1"]["mean"]}
    p_robust = all(r["vs_fedavg"] > 0 and r["vs_fedavg_trust"] > 0 for r in p_rows.values())

    # Q6: discrimination, threshold-free and at the operating point.
    gnn = doc["F_gnn"]["primary"]["overall"]
    auc = doc["G_trust_and_aggregation"]["primary"]["p_malicious_roc_auc"]
    sep = doc["G_trust_and_aggregation"]["primary"]["honest_vs_attacker"]
    # A trivial detector that flags nobody scores this accuracy; the GNN must beat it to be useful.
    majority = float(np.mean([1.0 - r["attacker_count"] / r["client_count"] for r in primary]))
    gnn_acc = gnn["accuracy"]["mean"]
    fraction_beating = float(np.mean([
        (r["methods"]["proposed"]["gnn_client_level"]["accuracy"]
         > 1.0 - r["attacker_count"] / r["client_count"]) for r in primary]))

    # Fraction swept: does Proposed hold its level as the attacker fraction rises?
    byf = doc["C_scenario"]["by_fraction_pooled_over_swept_scenarios"]
    slope = {m: [byf[f]["methods"][m]["f1"]["mean"] for f in ("0.20", "0.30", "0.40")]
             for m in METHOD_ORDER}

    return {
        "basis": "276 primary configurations, balanced test scope, stored artifacts only",
        "verdict_rule": "yes requires a positive mean difference, a positive median difference and "
                        "more wins than losses; otherwise mixed, or no when all three point the other "
                        "way",
        "q1_proposed_vs_standard_fedavg": verdict("proposed_minus_fedavg"),
        "q2_proposed_vs_fedavg_trust": verdict("proposed_minus_fedavg_trust"),
        "q1b_proposed_vs_centralized_mlp": verdict("proposed_minus_centralized"),
        "q3_by_scenario": {"per_scenario": scen,
                           "beats_both_federated_baselines_in":
                               [s for s, v in scen.items()
                                if v["beats_both_federated_baselines"]],
                           "does_not_in": [s for s, v in scen.items()
                                           if not v["beats_both_federated_baselines"]]},
        "q3b_attacker_fraction_trend": {
            "f1_at_20_30_40_pct": slope,
            "change_from_20_to_40": {m: slope[m][2] - slope[m][0] for m in METHOD_ORDER}},
        "q4_robust_across_k": {"per_k": k_rows,
                               "advantage_over_both_federated_baselines_at_every_k": k_robust},
        "q5_robust_under_non_iid": {"per_partition": p_rows,
                                    "advantage_over_both_federated_baselines_in_both": p_robust,
                                    "non_iid_minus_iid_f1":
                                        doc["E_partition"]["paired_within_configuration_f1"]},
        "q6_gnn_client_level_discrimination": {
            "roc_auc_of_p_malicious": auc,
            "malicious_probability_separation": sep["malicious_probability"],
            "operating_point_f1_mean": gnn["f1"]["mean"],
            "operating_point_f1_mean_with_zero_for_silent": (
                gnn["f1_with_zero_for_silent_detector"]["mean"]),
            "mean_accuracy": gnn_acc,
            "flag_nobody_baseline_accuracy": majority,
            "accuracy_above_that_baseline": bool(gnn_acc > majority),
            "configurations_beating_the_flag_nobody_baseline_pct": 100.0 * fraction_beating,
            "silent_detector_configurations": gnn["silent_detector_configurations"],
        },
    }


# ---------------------------------------------------------------------------- run
def run(root: Path) -> dict:
    runs = load(root)
    primary, degenerate = split(runs)
    doc = {
        "schema": "fdia-p17-analysis-v1",
        "source": {"runs": 312, "method_runs": 1248, "primary": 276, "degenerate": 36,
                   "seeds": sorted({r["seed"] for r in runs}),
                   "test_set_sha256": sorted({r["test_set_sha256"] for r in runs}),
                   "artifacts": f"{OUT_DIR}/runs/*.json"},
        "restraints": [
            "analysis only: no run file, model, definition or metric was modified or recomputed",
            "confusion matrices are never averaged; pooled counts are explicit sums",
            "the 36 attacker-majority configurations appear only under the stress heading",
            "no method is declared best outside what the computed numbers support",
        ],
        "A_overall_primary": analysis_a(primary),
        "B_pairwise": analysis_b(primary),
        "C_scenario": analysis_c(primary),
        "D_client_count": analysis_d(primary),
        "E_partition": analysis_e(primary),
        "F_gnn": analysis_f(primary, degenerate),
        "G_trust_and_aggregation": analysis_g(primary, degenerate),
        "H_graph": analysis_h(primary, degenerate),
        "I_convergence": analysis_i(primary),
        "J_degenerate_stress": analysis_j(degenerate),
    }
    doc["K_conclusion"] = analysis_k(doc, primary)
    return doc
