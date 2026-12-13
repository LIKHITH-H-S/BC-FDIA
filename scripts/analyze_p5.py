"""P5 analysis: every number is computed from results/p5/index/*.jsonl and the per-run files. Nothing typed in.

Outputs (results/p5/analysis/):
  comparison_<set>.csv      per (method, scenario, fraction, K, partition[, reference, setting]): mean, std, 95% CI
  method_summary.csv        per method over the attacked main cells (and clean cells separately)
  paired.json / paired.csv  paired differences (same seed, scenario, fraction, partition) + Wilcoxon signed-rank
  degradation.csv           record F1 / accuracy: attacked minus the same method's clean run (same seed, partition)
  gnn.json                  M7/M8 pooled node metrics on test seeds (from rounds.json p_k), per scenario
  coordination.json         M6/M8 coordination metrics per scenario
  summary.json              everything the report quotes
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fdia.gnn.train import node_metrics          # noqa: E402

IDX, OUT = ROOT / "results/p5/index", ROOT / "results/p5/analysis"
METRICS = ["client_f1", "honest_fpr", "attacker_detection_rate", "attacker_exclusion_rate", "client_roc_auc",
           "client_pr_auc", "record_f1", "record_balanced_accuracy", "record_accuracy", "record_loss", "asr",
           "attacker_weight_share", "mean_trust_honest", "mean_trust_attacker", "mean_stability_honest",
           "mean_stability_attacker", "mean_reliability_honest", "mean_reliability_attacker", "detection_latency",
           "fallback_rounds", "gnn_roc_auc", "gnn_pr_auc", "gnn_f1", "gnn_fpr", "coord_flagged_groups",
           "coord_group_precision", "coord_group_recall", "coord_honest_false_rate", "seconds"]
PAIRS = [("M1", "M2"), ("M1", "M5"), ("M5", "M6"), ("M5", "M7"), ("M6", "M8"), ("M3", "M4"), ("M4", "M5"),
         ("M1", "M8"), ("M7", "M8")]
PAIR_METRICS = ["record_f1", "asr", "attacker_weight_share", "client_f1", "honest_fpr", "record_balanced_accuracy"]
ORDER = ["clean", "A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy", "F_majority"]


def load(name):
    f = IDX / f"{name}.jsonl"
    if not f.exists():
        return []
    rows = {}
    for line in f.read_text().splitlines():
        r = json.loads(line)
        rows[r["run_id"]] = r                                   # last write wins (resume-safe)
    return list(rows.values())


def ci(v):
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return None, None, None, 0
    m = float(v.mean())
    if v.size < 2:
        return m, None, None, int(v.size)
    sd = float(v.std(ddof=1))
    h = float(stats.t.ppf(0.975, v.size - 1) * sd / math.sqrt(v.size))
    return m, sd, h, int(v.size)


def frac(r):
    return "" if r["fraction"] is None else r["fraction"]


def cell_key(r, extra=()):
    return (r["method"], r["scenario"], frac(r), r["K"], r["partition"], *[r[e] for e in extra])


def table(rows, extra=()):
    g = defaultdict(list)
    for r in rows:
        g[cell_key(r, extra)].append(r)
    out = []
    for k, rs in g.items():
        row = dict(zip(["method", "scenario", "fraction", "K", "partition", *extra], k))
        row["n_seeds"] = len(rs)
        row["num_attackers"] = rs[0]["num_attackers"]
        row["mean_active_attackers"] = float(np.mean([x["mean_active_attackers"] for x in rs]))
        for m in METRICS:
            mu, sd, h, n = ci([x.get(m) for x in rs])
            row[m], row[m + "_std"], row[m + "_ci95"], row[m + "_n"] = mu, sd, h, n
        out.append(row)
    sk = lambda r: (ORDER.index(r["scenario"]) if r["scenario"] in ORDER else 99, str(r["fraction"]), r["K"],
                    r["partition"], *[str(r[e]) for e in extra], r["method"])
    return sorted(out, key=sk)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def paired(rows, pairs, metrics, extra=()):
    by = {(r["method"], r["scenario"], frac(r), r["K"], r["partition"], r["seed"], *[r[e] for e in extra]): r
          for r in rows}
    res = {}
    for a, b in pairs:
        res[f"{b}-{a}"] = {}
        for met in metrics:
            diffs, cells = [], defaultdict(list)
            for k, ra in by.items():
                if k[0] != a or k[1] == "clean" and met in ("asr", "client_f1", "attacker_weight_share"):
                    continue
                rb = by.get((b, *k[1:]))
                if rb is None or ra.get(met) is None or rb.get(met) is None:
                    continue
                d = rb[met] - ra[met]
                diffs.append(d)
                cells[(k[1], k[2], k[4])].append(d)
            if not diffs:
                continue
            d = np.asarray(diffs)
            nz = d[d != 0]
            w = stats.wilcoxon(nz) if nz.size >= 1 and len(set(nz.tolist())) > 0 and nz.size > 0 else None
            mu, sd, h, n = ci(diffs)
            per_cell = {}
            for c, v in sorted(cells.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99,
                                                              str(kv[0][1]), kv[0][2])):
                m_, s_, h_, n_ = ci(v)
                per_cell["|".join(str(x) for x in c)] = {
                    "mean_diff": m_, "ci95": h_, "n": n_,
                    "verdict": ("no significant difference" if h_ is None or abs(m_) <= h_ else
                                ("b higher" if m_ > 0 else "b lower"))}
            res[f"{b}-{a}"][met] = {
                "n_pairs": n, "mean_diff": mu, "std": sd, "ci95": h,
                "wins_b": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses_b": int((d < 0).sum()),
                "wilcoxon_p": float(w.pvalue) if w is not None else None,
                "wilcoxon_note": "two-sided signed-rank over all paired (cell, partition, seed); zero differences dropped",
                "significant_at_0.05": bool(w is not None and w.pvalue < 0.05),
                "per_cell": per_cell}
    return res


def degradation(rows, extra=()):
    clean = {(r["method"], r["K"], r["partition"], r["seed"], *[r[e] for e in extra]): r for r in rows
             if r["scenario"] == "clean"}
    g = defaultdict(list)
    for r in rows:
        if r["scenario"] == "clean":
            continue
        c = clean.get((r["method"], r["K"], r["partition"], r["seed"], *[r[e] for e in extra]))
        if c is None:
            continue
        g[cell_key(r, extra)].append((r["record_f1"] - c["record_f1"], r["record_accuracy"] - c["record_accuracy"],
                                      r["asr"] - (c.get("asr") or 0.0) if r["asr"] is not None else None))
    out = []
    for k, v in g.items():
        row = dict(zip(["method", "scenario", "fraction", "K", "partition", *extra], k))
        for i, nm in enumerate(("record_f1_minus_clean", "record_accuracy_minus_clean")):
            row[nm], _, row[nm + "_ci95"], row["n"] = ci([x[i] for x in v])
        out.append(row)
    return out


def attack_impact(set_name, rows):
    """ASR(attacked) - ASR of the same primitive(s) in the same method's clean run (same seed, partition, K).
    Clean-run 'ASR' = share of test copies of that primitive the clean global model classifies normal."""
    def load_m(r):
        return json.loads((ROOT / "results/p5/runs" / set_name / r["run_id"] / "metrics.json").read_text())["record_level"]
    clean = {(r["method"], r["K"], r["partition"], r["seed"], r.get("reference"), r.get("setting")): load_m(r)
             for r in rows if r["scenario"] == "clean"}
    g = defaultdict(list)
    for r in rows:
        if r["scenario"] == "clean":
            continue
        c = clean.get((r["method"], r["K"], r["partition"], r["seed"], r.get("reference"), r.get("setting")))
        if c is None:
            continue
        m = load_m(r)
        prims = m["attackers_primitives"]
        if not prims:
            continue
        base = float(np.mean([1.0 - c["per_primitive_detection_rate"][p] for p in prims]))
        g[cell_key(r)].append((m["attack_success_rate"] - base, base, m["f1"] - c["f1"]))
    out = []
    for k, v in g.items():
        row = dict(zip(["method", "scenario", "fraction", "K", "partition"], k))
        row["attack_impact"], _, row["attack_impact_ci95"], row["n"] = ci([x[0] for x in v])
        row["clean_asr_same_primitive"] = ci([x[1] for x in v])[0]
        row["record_f1_minus_clean"], _, row["record_f1_minus_clean_ci95"], _ = ci([x[2] for x in v])
        out.append(row)
    return sorted(out, key=lambda r: (ORDER.index(r["scenario"]), str(r["fraction"]), r["partition"], r["method"]))


def gnn_pooled(set_name, rows):
    """Pool p_k over test runs per variant: honest + malicious clients, all rounds (identity labels, P4 convention)."""
    res = {}
    for m in ("M7", "M8"):
        per_sc = defaultdict(lambda: ([], [], []))
        th = None
        for r in rows:
            if r["method"] != m:
                continue
            d = ROOT / "results/p5/runs" / set_name / r["run_id"]
            led = json.loads((d / "rounds.json").read_text())
            gt = json.loads((d / "ground_truth.json").read_text())
            th = th or json.loads((d / "meta.json").read_text())["gnn"]["p_thr"]
            ident = {c["client_id"]: int(c["is_malicious"]) for c in gt["clients"]}
            act = {(x["round"], c["client_id"]): c["active"] for x in gt["rounds"] for c in x["clients"]}
            for key in (r["scenario"], "overall"):
                P, Y, A = per_sc[key]
                for rd in led["rounds"]:
                    for c in rd["clients"]:
                        P.append(c["p_malicious"]); Y.append(ident[c["client_id"]])
                        A.append(bool(act[(rd["round"], c["client_id"])]))
        res[m] = {"p_thr": th, "selected_on": "validation seeds 30-39 (P4); not changed in P5"}
        for key, (P, Y, A) in per_sc.items():
            P, Y, A = np.asarray(P), np.asarray(Y), np.asarray(A)
            mask = (Y == 0) | A
            res[m][key] = {"all_rounds": node_metrics(P, Y, th), "active_rounds": node_metrics(P[mask], Y[mask], th)}
    return res


def coordination_summary(rows):
    out = {}
    for m in ("M6", "M8"):
        for sc in ORDER:
            rs = [r for r in rows if r["method"] == m and r["scenario"] == sc]
            if not rs:
                continue
            files = [json.loads((ROOT / "results/p5/runs" / r["set"] / r["run_id"] / "metrics.json").read_text())
                     ["coordination"] for r in rs]
            agg = {"runs": len(rs), "candidate_components": sum(f["candidate_components"] for f in files),
                   "dense_groups": sum(f["dense_groups"] for f in files),
                   "coordinated_groups_flagged": sum(f["coordinated_groups_flagged"] for f in files),
                   "flagged_matching_true_group": sum(f["flagged_groups_matching_a_true_group"] for f in files),
                   "true_groups_detected": sum(f["true_groups_detected"] for f in files),
                   "true_groups": sum(len(f["true_groups"]) for f in files),
                   "condition_counts_over_dense_groups": {k: sum(f["dense_group_condition_counts"][k] for f in files)
                                                          for k in files[0]["dense_group_condition_counts"]},
                   "dense_group_size_hist": {str(s): sum(f["dense_group_sizes"].count(s) for f in files)
                                             for s in sorted({x for f in files for x in f["dense_group_sizes"]})},
                   "mean_persistence_fraction": ci([f["mean_persistence_fraction"] for f in files])[0],
                   "honest_false_coordination_rate": ci([f["honest_false_coordination_rate"] for f in files])[0],
                   "indicator_rates": {k: {g: ci([f["indicator_rates"][k][g] for f in files])[0]
                                           for g in ("honest", "malicious")}
                                       for k in files[0]["indicator_rates"]}}
            agg["group_precision"] = (agg["flagged_matching_true_group"] / agg["coordinated_groups_flagged"]
                                      if agg["coordinated_groups_flagged"] else None)
            agg["group_recall"] = agg["true_groups_detected"] / agg["true_groups"] if agg["true_groups"] else None
            out[f"{m}|{sc}"] = agg
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {s: load(s) for s in ("main", "shifted", "scale", "majority", "loo", "sensitivity")}
    summary = {"run_counts": {s: len(v) for s, v in sets.items()}}
    extra = {"majority": ("reference",), "sensitivity": ("setting",)}
    for s, rows in sets.items():
        if rows:
            write_csv(OUT / f"comparison_{s}.csv", table(rows, extra.get(s, ())))
    main_rows = sets["main"]
    # method-level summaries
    msum = []
    for m in [f"M{i}" for i in range(1, 9)]:
        for kind, sel in (("attacked", lambda r: r["scenario"] != "clean"), ("clean", lambda r: r["scenario"] == "clean")):
            rs = [r for r in main_rows if r["method"] == m and sel(r)]
            if not rs:
                continue
            row = {"method": m, "cells": kind, "runs": len(rs)}
            for met in METRICS:
                row[met], row[met + "_std"], row[met + "_ci95"], row[met + "_n"] = ci([r.get(met) for r in rs])
            msum.append(row)
    write_csv(OUT / "method_summary.csv", msum)
    summary["method_summary"] = msum
    pr = paired(main_rows, PAIRS, PAIR_METRICS)
    (OUT / "paired.json").write_text(json.dumps(pr, indent=1))
    flat = [{"pair": p, "metric": met, **{k: v for k, v in d.items() if k != "per_cell"}, "holm_p": None,
             "significant_holm": None} for p, md in pr.items() for met, d in md.items()]
    # Holm-Bonferroni over the family of the five required comparisons x tested metrics
    fam = [x for x in flat if x["pair"] in ("M2-M1", "M5-M1", "M6-M5", "M7-M5", "M8-M6") and x["wilcoxon_p"] is not None]
    fam.sort(key=lambda x: x["wilcoxon_p"])
    run_max = 0.0
    for i, x in enumerate(fam):
        run_max = max(run_max, min(1.0, (len(fam) - i) * x["wilcoxon_p"]))
        x["holm_p"] = run_max
        x["significant_holm"] = run_max < 0.05
    write_csv(OUT / "paired.csv", flat)
    summary["paired_overall"] = flat
    dg = degradation(main_rows)
    write_csv(OUT / "degradation.csv", dg)
    ai = attack_impact("main", main_rows)
    write_csv(OUT / "attack_impact_main.csv", ai)
    summary["attack_impact_main"] = ai
    if sets["scale"]:
        write_csv(OUT / "attack_impact_scale.csv", attack_impact("scale", sets["scale"]))
    # leave-one-out vs M8 (paired on the same cells; M8 rows from main/majority sets with default fractions)
    loo = sets["loo"]
    if loo:
        defaults = {"B_independent": 0.3, "D_on_off": 0.2, "E_stealthy": 0.3}
        ref = [dict(r, fraction=None) for r in main_rows if r["method"] in ("M8",)
               and (r["fraction"] is None or defaults.get(r["scenario"]) == r["fraction"])]
        lo_rows = [dict(r, fraction=None) for r in loo] + ref       # M8 F reference runs are in the loo set
        loo_pr = paired(lo_rows, [("M8", v) for v in ("M8-no_memory", "M8-no_variance", "M8-no_coordination",
                                                       "M8-no_gnn", "M8-no_coord_features")], PAIR_METRICS)
        (OUT / "loo_paired.json").write_text(json.dumps(loo_pr, indent=1))
        summary["loo_paired_overall"] = [{"pair": p, "metric": met, **{k: v for k, v in d.items() if k != "per_cell"}}
                                         for p, md in loo_pr.items() for met, d in md.items()]
    sens = sets["sensitivity"]
    if sens:
        base = [dict(r, setting="main") for r in main_rows if r["method"] == "M8" and r["partition"] == "iid"
                and r["scenario"] in ("C_coordinated", "D_on_off") and (r["fraction"] in (None, 0.2))]
        srows = [dict(r, fraction=None) for r in sens] + [dict(r, fraction=None) for r in base]
        st = table(srows, ("setting",))
        write_csv(OUT / "sensitivity_table.csv", st)
        summary["sensitivity"] = st
    if main_rows:
        summary["gnn_main"] = gnn_pooled("main", main_rows)
    if sets["shifted"]:
        summary["gnn_shifted"] = gnn_pooled("shifted", sets["shifted"])
        pr_s = paired(sets["shifted"], PAIRS, PAIR_METRICS)
        (OUT / "paired_shifted.json").write_text(json.dumps(pr_s, indent=1))
        summary["paired_shifted_overall"] = [{"pair": p, "metric": met, **{k: v for k, v in d.items() if k != "per_cell"}}
                                             for p, md in pr_s.items() for met, d in md.items()]
    (OUT / "gnn.json").write_text(json.dumps({k: v for k, v in summary.items() if k.startswith("gnn")}, indent=1))
    if main_rows:
        co = coordination_summary(main_rows)
        (OUT / "coordination.json").write_text(json.dumps(co, indent=1))
        summary["coordination_main"] = co
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary["run_counts"]))


if __name__ == "__main__":
    main()
