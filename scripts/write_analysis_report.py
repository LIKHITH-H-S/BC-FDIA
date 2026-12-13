"""Render results/p17/analysis/analysis.json as a full-table markdown report. Read-only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fdia.analysis.matrix_analysis import LABELS, METHOD_ORDER, METRICS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOC = json.loads((ROOT / "results/p17/analysis/analysis.json").read_text())
L = []


def w(s: str = "") -> None:
    L.append(s)


def num(x, p: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{p}f}"


def sgn(x, p: int = 4) -> str:
    return "n/a" if x is None else f"{x:+.{p}f}"


def method_table(block: dict, metric_list=METRICS) -> None:
    w("| Method | " + " | ".join(f"{m} mean ± sd" for m in metric_list) + " |")
    w("|---|" + "---|" * len(metric_list))
    for m in METHOD_ORDER:
        cells = []
        for k in metric_list:
            d = block[m][k]
            cells.append(f"{num(d.get('mean'))} ± {num(d.get('std'))}")
        w(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    w()


def grouped_table(block: dict, metric: str = "f1", label: str = "Group") -> None:
    w(f"| {label} | n | " + " | ".join(LABELS[m] for m in METHOD_ORDER) + " |")
    w("|---|---|" + "---|" * len(METHOD_ORDER))
    for g, v in block.items():
        row = " | ".join(num(v["methods"][m][metric].get("mean")) for m in METHOD_ORDER)
        w(f"| {g} | {v['configurations']} | {row} |")
    w()


def gnn_table(block: dict, label: str = "Group") -> None:
    w(f"| {label} | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |")
    w("|---|---|---|---|---|---|---|---|")
    for g, v in block.items():
        w(f"| {g} | {v['configurations']} | {num(v['accuracy'].get('mean'))} | "
          f"{num(v['precision'].get('mean'))} | {num(v['recall'].get('mean'))} | "
          f"{num(v['f1'].get('mean'))} | "
          f"{num(v['f1_with_zero_for_silent_detector'].get('mean'))} | "
          f"{v['silent_detector_configurations']} |")
    w()


# ---------------------------------------------------------------------------- header
src = DOC["source"]
w("# Step 10 — Analysis of the completed 312-configuration experiment")
w()
w(f"Source: `{src['artifacts']}` — {src['runs']} configurations, {src['method_runs']} method runs, "
  f"seeds {src['seeds']}, one shared held-out test set "
  f"(`{src['test_set_sha256'][0][:16]}…`). "
  f"{src['primary']} primary configurations and {src['degenerate']} attacker-majority "
  f"configurations held separately.")
w()
for r in DOC["restraints"]:
    w(f"- {r}")
w()
a = DOC["A_overall_primary"]
w(f"Primary test scope: **{a['scope']}** — {a['scope_note']}.")
w()

# ---------------------------------------------------------------------------- A
w("## Analysis A — Overall primary comparison")
w()
w(f"All {a['configurations']} primary configurations, balanced scope.")
w()
w("| Method | Accuracy | Precision | Recall | F1 | F1 min | F1 median | F1 max |")
w("|---|---|---|---|---|---|---|---|")
for m in METHOD_ORDER:
    d = a["methods"][m]
    w(f"| {LABELS[m]} | {num(d['accuracy']['mean'])} ± {num(d['accuracy']['std'])} "
      f"| {num(d['precision']['mean'])} ± {num(d['precision']['std'])} "
      f"| {num(d['recall']['mean'])} ± {num(d['recall']['std'])} "
      f"| **{num(d['f1']['mean'])} ± {num(d['f1']['std'])}** "
      f"| {num(d['f1']['min'])} | {num(d['f1']['median'])} | {num(d['f1']['max'])} |")
w()
w("### By seed (mean F1)")
w()
w("| Seed | n | " + " | ".join(LABELS[m] for m in METHOD_ORDER) + " |")
w("|---|---|" + "---|" * len(METHOD_ORDER))
for s, v in a["by_seed"].items():
    w(f"| {s} | {v['configurations']} | "
      + " | ".join(num(v["methods"][m]["f1"]["mean"]) for m in METHOD_ORDER) + " |")
w()
w("### Pooled confusion counts (sums, not averages)")
w()
w("Micro metrics weight every test record equally; the macro means above weight every "
  "configuration equally. Both are reported; neither replaces the other.")
w()
w("| Method | TP | FP | FN | TN | micro-Acc | micro-Prec | micro-Rec | micro-F1 |")
w("|---|---|---|---|---|---|---|---|---|")
for m in METHOD_ORDER:
    p = a["pooled_counts"][m]
    c = p["pooled_confusion_counts"]
    w(f"| {LABELS[m]} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} | "
      f"{num(p['micro_accuracy'])} | {num(p['micro_precision'])} | {num(p['micro_recall'])} | "
      f"{num(p['micro_f1'])} |")
w()
w("### Robustness across the other test scopes (mean F1)")
w()
w("| Scope | " + " | ".join(LABELS[m] for m in METHOD_ORDER) + " |")
w("|---|" + "---|" * len(METHOD_ORDER))
for s, blk in a["robustness_other_scopes"].items():
    w(f"| {s} | " + " | ".join(num(blk[m]["f1"].get("mean")) for m in METHOD_ORDER) + " |")
w()
w("`original` holds only the 150 held-out clean records, so it contains no positives: recall and F1 "
  "are undefined there and are reported as such rather than as zero.")
w()

# ---------------------------------------------------------------------------- B
b = DOC["B_pairwise"]
w("## Analysis B — Pairwise method differences")
w()
w(f"Test: {b['test']}.")
w()
w(f"Why paired: {b['why_paired']}.")
w()
w("Assumptions and limits:")
for x in b["assumptions_and_limits"]:
    w(f"- {x}")
w()
for pair, blk in b["configuration_level"].items():
    w(f"### {pair.replace('_minus_', ' − ')} (n = {blk['f1']['n']} configurations)")
    w()
    w("| Metric | Mean diff | Median diff | SD | Better % | Tied % | Worse % | Wilcoxon p | "
      "rank-biserial r | Cliff's δ |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for k in METRICS:
        r = blk[k]
        p = r.get("wilcoxon_p")
        w(f"| {k} | {sgn(r['mean_difference'])} | {sgn(r['median_difference'])} | "
          f"{num(r['std_difference'])} | {r['better_pct']:.1f} | {r['tied_pct']:.1f} | "
          f"{r['worse_pct']:.1f} | {'n/a' if p is None else f'{p:.3e}'} | "
          f"{sgn(r.get('rank_biserial_r'), 3)} | {sgn(r['cliffs_delta'], 3)} |")
    w()
w("### Cell level, three seeds collapsed to one mean (n = 92 units)")
w()
w("| Comparison | Metric | Mean diff | Median diff | Better % | Worse % | Wilcoxon p | Cliff's δ |")
w("|---|---|---|---|---|---|---|---|")
for pair, blk in b["cell_level_seeds_collapsed"].items():
    for k in METRICS:
        r = blk[k]
        p = r.get("wilcoxon_p")
        w(f"| {pair.replace('_minus_', ' − ')} | {k} | {sgn(r['mean_difference'])} | "
          f"{sgn(r['median_difference'])} | {r['better_pct']:.1f} | {r['worse_pct']:.1f} | "
          f"{'n/a' if p is None else f'{p:.3e}'} | {sgn(r['cliffs_delta'], 3)} |")
w()

# ---------------------------------------------------------------------------- C
c = DOC["C_scenario"]
w("## Analysis C — Scenario analysis")
w()
w("### By scenario (mean F1)")
w()
grouped_table(c["by_scenario"], "f1", "Scenario")
w("### By scenario and attacker fraction (mean F1)")
w()
grouped_table(c["by_scenario_and_fraction"], "f1", "Scenario @ fraction")
w("### By attacker fraction, swept scenarios pooled (mean F1)")
w()
grouped_table(c["by_fraction_pooled_over_swept_scenarios"], "f1", "Fraction")
w("Pinned scenarios, where a fraction does not apply:")
for s, why in c["pinned_scenarios"].items():
    w(f"- `{s}`: {why}")
w()
for metric in ("accuracy", "precision", "recall"):
    w(f"### By scenario (mean {metric})")
    w()
    grouped_table(c["by_scenario"], metric, "Scenario")

# ---------------------------------------------------------------------------- D
d = DOC["D_client_count"]
w("## Analysis D — Client-count scaling")
w()
for metric in METRICS:
    w(f"### Mean {metric} by client count")
    w()
    grouped_table(d["by_client_count"], metric, "K")
w("K = 5 carries 60 rather than 72 primary configurations because `C_coordinated` and `C_sub` at "
  "K = 5 are attacker-majority and are held in the stress set.")
w()

# ---------------------------------------------------------------------------- E
e = DOC["E_partition"]
w("## Analysis E — IID vs non-IID")
w()
for metric in METRICS:
    w(f"### Mean {metric} by partition")
    w()
    grouped_table(e["by_partition"], metric, "Partition")
w("### Change from IID to non-IID")
w()
w("| Method | ΔF1 | ΔAccuracy | ΔPrecision | ΔRecall | Paired ΔF1 (mean) | Paired ΔF1 (median) | "
  "Degraded % of 138 pairs |")
w("|---|---|---|---|---|---|---|---|")
for m in METHOD_ORDER:
    v = e["non_iid_minus_iid_mean"][m]
    pd = e["paired_within_configuration_f1"][m]
    w(f"| {LABELS[m]} | {sgn(v['f1'])} | {sgn(v['accuracy'])} | {sgn(v['precision'])} | "
      f"{sgn(v['recall'])} | {sgn(pd['mean_f1_change'])} | {sgn(pd['median_f1_change'])} | "
      f"{pd['degraded_pct']:.1f} |")
w()
w("Pairs are the same (scenario, fraction, K, seed) run under both partitions.")
w()

# ---------------------------------------------------------------------------- F
f = DOC["F_gnn"]
w("## Analysis F — GNN client-level performance")
w()
w(f"{f['separation_note'].capitalize()}.")
w()
o = f["primary"]["overall"]
w("### Overall, primary configurations")
w()
w("| Metric | Mean ± sd | Min | Median | Max | n | Undefined |")
w("|---|---|---|---|---|---|---|")
for k in METRICS:
    r = o[k]
    w(f"| {k} | {num(r.get('mean'))} ± {num(r.get('std'))} | {num(r.get('min'))} | "
      f"{num(r.get('median'))} | {num(r.get('max'))} | {r.get('n')} | {r.get('undefined', 0)} |")
w()
w(f"F1 read as 0 where the detector flagged nobody: **{num(o['f1_with_zero_for_silent_detector']['mean'])}**. "
  f"Silent-detector configurations: **{o['silent_detector_configurations']}** "
  f"({o['silent_detector_pct']:.1f}%) — these have tp = fp = 0, so precision is 0/0.")
w()
for title, key, label in (("By scenario", "by_scenario", "Scenario"),
                          ("By attacker fraction (swept scenarios)", "by_attacker_fraction",
                           "Fraction"),
                          ("By client count", "by_client_count", "K"),
                          ("By partition", "by_partition", "Partition"),
                          ("By attacker share", "by_attacker_share_band", "Share")):
    w(f"### {title}")
    w()
    gnn_table(f["primary"][key], label)
s = f["degenerate_stress_analysis"]
w("### Degenerate stress analysis — the 36 attacker-majority configurations")
w()
gnn_table({"overall": s["overall"]}, "Set")
gnn_table(s["by_scenario"], "Scenario")
gnn_table(s["by_client_count"], "K")
w(f"Complete collapse (F1 = 0): **{s['complete_collapse_f1_zero']['configurations']} of "
  f"{s['complete_collapse_f1_zero']['of']}** — "
  + ", ".join(f"`{x}`" for x in s["complete_collapse_f1_zero"]["experiment_ids"])
  + f". Zero recall in {s['recall_zero']}.")
w()
asf = f["attacker_share_vs_f1"]
w(f"Attacker share against client-level F1 across all {asf['n']} configurations: "
  f"Spearman ρ = **{sgn(asf['spearman_rho'], 3)}**, p = {asf['p']:.3e}. {asf['convention'].capitalize()}. "
  f"{asf['caveat'].capitalize()}.")
w()

# ---------------------------------------------------------------------------- G
g = DOC["G_trust_and_aggregation"]
w("## Analysis G — Trust and aggregation behaviour")
w()
w(f"Source: {g['source']}.")
w()
w(f"{g['identity_note'].capitalize()}.")
w()
for name, blk in (("Primary configurations", g["primary"]),
                  ("Degenerate stress analysis", g["degenerate_stress_analysis"])):
    w(f"### {name}")
    w()
    w(f"Client-rounds: {blk['client_rounds']['honest']} honest, "
      f"{blk['client_rounds']['attacker']} attacker.")
    w()
    w("| Quantity | Honest mean ± sd | Attacker mean ± sd | Difference | Cohen's d | "
      "Mann–Whitney p |")
    w("|---|---|---|---|---|---|")
    for field, label in (("T", "malicious_probability"), ("p_malicious", "malicious_probability"),
                         ("S_k", "S"), ("alpha_k", "weight")):
        pass
    for field, label in (("T", "trust"), ("p_malicious", "malicious_probability"),
                         ("S_k", "S"), ("alpha_k", "weight")):
        h = blk["distributions"]["honest"][field]
        at = blk["distributions"]["attacker"][field]
        cm = blk["honest_vs_attacker"][label]
        w(f"| `{field}` | {num(h['mean'], 5)} ± {num(h['std'], 5)} | "
          f"{num(at['mean'], 5)} ± {num(at['std'], 5)} | {sgn(cm['difference'], 5)} | "
          f"{sgn(cm['cohens_d'], 3)} | {cm['mann_whitney_p']:.2e} |")
    w()
    w("| Within-round correlation | Mean | sd | Min | Max | Rounds |")
    w("|---|---|---|---|---|---|")
    for k, v in blk["within_round_correlations"].items():
        w(f"| {k} | {sgn(v['mean'])} | {num(v['std'])} | {sgn(v['min'])} | {sgn(v['max'])} | "
          f"{v['n']} |")
    w()
    zw = blk["zero_weight_client_rounds"]
    zp = blk["zero_weight_pct"]
    w(f"Client-rounds receiving zero aggregation weight: attacker {zw['attacker']} "
      f"({num(zp['attacker'], 3)}%), honest {zw['honest']} ({num(zp['honest'], 3)}%).")
    w()
    auc = blk["p_malicious_roc_auc"]
    w(f"Threshold-free separation of P(malicious): ROC AUC = **{num(auc['auc'])}** "
      f"(chance {auc['chance']}, p = {auc['p']:.2e}).")
    w()

# ---------------------------------------------------------------------------- H
h = DOC["H_graph"]
w("## Analysis H — Dynamic graph behaviour")
w()
w(f"Source: {h['source']}.")
w()
w(f"What is stored: {h['what_is_stored']}.")
w()
w(f"Threshold: {h['threshold_evidence']}.")
w()
w(f"Top-K: {h['top_k_note']}.")
w()
for name, blk in (("Primary configurations", h["primary"]),
                  ("Degenerate stress analysis", h["degenerate_stress_analysis"])):
    w(f"### {name}")
    w()
    w(f"| Quantity | Mean ± sd | Min | Max |")
    w("|---|---|---|---|")
    for key, label in (("mean_degree", "Mean degree"),
                       ("mean_edges_per_round", "Selected edges per round"),
                       ("edge_density_of_possible_pairs", "Edge density of all K(K−1)/2 pairs")):
        v = blk[key]
        w(f"| {label} | {num(v['mean'], 3)} ± {num(v['std'], 3)} | {num(v['min'], 3)} | "
          f"{num(v['max'], 3)} |")
    w(f"| Highest degree observed | {blk['max_degree_observed']} | | |")
    w()
    ew = blk["selected_edge_weights"]
    w(f"Selected-edge cosine over {ew['edges']} edges: mean {num(ew['mean'])}, "
      f"p05 {num(ew['p05'])}, p25 {num(ew['p25'])}, median {num(ew['median'])}, "
      f"p75 {num(ew['p75'])}, p95 {num(ew['p95'])}, max {num(ew['max'])}; "
      f"**{ew['below_threshold']}** below 0.30.")
    w()
    iso = blk["isolation"]
    w(f"Degree-zero client-rounds: attacker "
      f"{iso['attacker_client_rounds_with_degree_zero']}/{iso['attacker_client_rounds']} "
      f"({num(iso['attacker_isolated_pct'], 2)}%), honest "
      f"{iso['honest_client_rounds_with_degree_zero']}/{iso['honest_client_rounds']} "
      f"({num(iso['honest_isolated_pct'], 2)}%).")
    w()
    ec = blk["edge_composition"]
    w(f"Edge composition: honest–honest {ec['honest_honest_edges']}, "
      f"honest–attacker {ec['cross_honest_attacker_edges']}, "
      f"attacker–attacker {ec['attacker_attacker_edges']}, "
      f"total {ec['total_selected_edges']}.")
    w()
    hv = blk["honest_vs_attacker_degree"]
    w(f"Mean degree: honest {num(hv['honest']['mean'], 3)}, "
      f"attacker {num(hv['attacker']['mean'], 3)}.")
    w()
    w("| K | top-K | Mean degree | Selected edges | Density |")
    w("|---|---|---|---|---|")
    for k, v in blk["by_client_count"].items():
        w(f"| {k} | {v['top_k']} | {num(v['mean_degree']['mean'], 3)} | "
          f"{num(v['mean_edges']['mean'], 2)} | {num(v['density']['mean'])} |")
    w()
    w("| Scenario | Mean degree | Mean attacker degree |")
    w("|---|---|---|")
    for k, v in blk["by_scenario"].items():
        w(f"| {k} | {num(v['mean_degree']['mean'], 3)} | "
          f"{num(v['attacker_degree'].get('mean'), 3)} |")
    w()
    w("| Partition | Mean degree | Selected edges |")
    w("|---|---|---|")
    for k, v in blk["by_partition"].items():
        w(f"| {k} | {num(v['mean_degree']['mean'], 3)} | {num(v['mean_edges']['mean'], 2)} |")
    w()

# ---------------------------------------------------------------------------- I
i = DOC["I_convergence"]
w("## Analysis I — 30-round convergence behaviour")
w()
w("| Method | Unit | Steps | Initial | Final | Best | Step of best | Final − initial | "
  "Ended above start % | Best was last step % | Spearman ρ of the mean curve |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for m in METHOD_ORDER:
    v = i[m]
    w(f"| {LABELS[m]} | {v['unit']} | {v['steps']} | "
      f"{num(v['initial_validation_accuracy']['mean'])} | "
      f"{num(v['final_validation_accuracy']['mean'])} | "
      f"{num(v['best_validation_accuracy']['mean'])} | "
      f"{num(v['round_of_best']['mean'], 1)} | {sgn(v['final_minus_initial']['mean'])} | "
      f"{v['configurations_that_ended_above_their_start_pct']:.1f} | "
      f"{v['configurations_whose_best_was_the_last_step_pct']:.1f} | "
      f"{sgn(v['monotone_trend_spearman']['rho'], 3)} |")
w()
w("Validation accuracy is measured on the 150-record validation split, never on the test split.")
w()
w("### Mean validation accuracy curve")
w()
w("| Round | " + " | ".join(LABELS[m] for m in ("fedavg", "fedavg_trust", "proposed")) + " |")
w("|---|---|---|---|")
for r in range(30):
    w(f"| {r + 1} | "
      + " | ".join(num(i[m]["mean_curve"][r]) for m in ("fedavg", "fedavg_trust", "proposed"))
      + " |")
w()
w("The Centralized MLP is trained for 60 epochs rather than 30 federated rounds, so its curve is "
  "not on the same axis and is reported separately.")
w()
w("| Epoch | Centralized MLP |")
w("|---|---|")
for r in (0, 1, 2, 4, 9, 19, 29, 39, 49, 59):
    w(f"| {r + 1} | {num(i['centralized']['mean_curve'][r])} |")
w()
tr = i["proposed_internal_trend_descriptive"]
w(f"### Proposed internals by round — {tr['note']}")
w()
w("| Round | Mean T | Mean P | Attacker mean P | Attacker mean α | Honest mean α |")
w("|---|---|---|---|---|---|")
for r in tr["rounds"]:
    w(f"| {r['round']} | {num(r['mean_T'], 5)} | {num(r['mean_P'])} | "
      f"{num(r['attacker_mean_P'])} | {num(r['attacker_mean_alpha'], 5)} | "
      f"{num(r['honest_mean_alpha'], 5)} |")
w()

# ---------------------------------------------------------------------------- J
j = DOC["J_degenerate_stress"]
w("## Analysis J — Degenerate stress analysis")
w()
w(f"**{j['label']}.** Definition: {j['definition']}. Excluded from {j['excluded_from']}.")
w()
w(f"{j['configurations']} configurations. Composition: "
  + ", ".join(f"`{k}` = {v}" for k, v in j["composition"].items()) + ".")
w()
w("### Record-level, all four methods")
w()
method_table(j["record_level"])
w("| Method | F1 min | F1 median | F1 max |")
w("|---|---|---|---|")
for m in METHOD_ORDER:
    v = j["record_level"][m]["f1"]
    w(f"| {LABELS[m]} | {num(v['min'])} | {num(v['median'])} | {num(v['max'])} |")
w()
w("### Record-level F1 by attacker share")
w()
grouped_table(j["record_level_by_attacker_share"], "f1", "Attackers / K")
w("### GNN client-level by attacker share")
w()
gnn_table(j["gnn_by_attacker_share"], "Attackers / K")
w("### Pooled confusion counts in the stress set (sums, not averages)")
w()
w("| Method | TP | FP | FN | TN | micro-F1 |")
w("|---|---|---|---|---|---|")
for m in METHOD_ORDER:
    p = j["pooled_counts"][m]
    cc = p["pooled_confusion_counts"]
    w(f"| {LABELS[m]} | {cc['tp']} | {cc['fp']} | {cc['fn']} | {cc['tn']} | "
      f"{num(p['micro_f1'])} |")
w()

# ---------------------------------------------------------------------------- K
k = DOC["K_conclusion"]
w("## Analysis K — Research conclusion")
w()
w(f"Basis: {k['basis']}. Verdict rule: {k['verdict_rule']}.")
w()
w("| Question | Verdict | Mean ΔF1 | Median ΔF1 | Better % | Worse % | Wilcoxon p | "
  "Cell-level p |")
w("|---|---|---|---|---|---|---|---|")
for q, title in (("q1_proposed_vs_standard_fedavg", "1. Proposed vs Standard FedAvg"),
                 ("q2_proposed_vs_fedavg_trust", "2. Proposed vs FedAvg + Trust"),
                 ("q1b_proposed_vs_centralized_mlp", "— Proposed vs Centralized MLP")):
    v = k[q]
    w(f"| {title} | **{v['answer']}** | {sgn(v['mean_difference'])} | "
      f"{sgn(v['median_difference'])} | {v['better_pct']:.1f} | {v['worse_pct']:.1f} | "
      f"{v['wilcoxon_p']:.3e} | "
      f"{'n/a' if v['cell_level_wilcoxon_p'] is None else f'{v['cell_level_wilcoxon_p']:.3f}'} |")
w()
w("### 3. By attack scenario")
w()
w("| Scenario | Proposed F1 | vs FedAvg | vs FedAvg + Trust | vs Centralized | "
  "Beats both federated baselines |")
w("|---|---|---|---|---|---|")
for s_, v in k["q3_by_scenario"]["per_scenario"].items():
    w(f"| {s_} | {num(v['proposed_f1'])} | {sgn(v['vs_fedavg'])} | {sgn(v['vs_fedavg_trust'])} | "
      f"{sgn(v['vs_centralized'])} | {'yes' if v['beats_both_federated_baselines'] else 'no'} |")
w()
w("### 3b. Attacker fraction trend (mean F1)")
w()
w("| Method | 20% | 30% | 40% | 40% − 20% |")
w("|---|---|---|---|---|")
for m in METHOD_ORDER:
    v = k["q3b_attacker_fraction_trend"]["f1_at_20_30_40_pct"][m]
    w(f"| {LABELS[m]} | {num(v[0])} | {num(v[1])} | {num(v[2])} | "
      f"{sgn(k['q3b_attacker_fraction_trend']['change_from_20_to_40'][m])} |")
w()
w("### 4. Across client counts")
w()
w(f"Advantage over both federated baselines at every K: "
  f"**{k['q4_robust_across_k']['advantage_over_both_federated_baselines_at_every_k']}**.")
w()
w("| K | Proposed F1 | vs FedAvg | vs FedAvg + Trust | vs Centralized |")
w("|---|---|---|---|---|")
for kk, v in k["q4_robust_across_k"]["per_k"].items():
    w(f"| {kk} | {num(v['proposed_f1'])} | {sgn(v['vs_fedavg'])} | {sgn(v['vs_fedavg_trust'])} | "
      f"{sgn(v['vs_centralized'])} |")
w()
w("### 5. Under non-IID partitioning")
w()
w(f"Advantage over both federated baselines in both partitions: "
  f"**{k['q5_robust_under_non_iid']['advantage_over_both_federated_baselines_in_both']}**.")
w()
w("| Partition | Proposed F1 | vs FedAvg | vs FedAvg + Trust | vs Centralized |")
w("|---|---|---|---|---|")
for pp, v in k["q5_robust_under_non_iid"]["per_partition"].items():
    w(f"| {pp} | {num(v['proposed_f1'])} | {sgn(v['vs_fedavg'])} | {sgn(v['vs_fedavg_trust'])} | "
      f"{sgn(v['vs_centralized'])} |")
w()
q6 = k["q6_gnn_client_level_discrimination"]
w("### 6. GNN client-level maliciousness discrimination")
w()
w(f"- ROC AUC of P(malicious), attacker vs honest client-rounds: "
  f"**{num(q6['roc_auc_of_p_malicious']['auc'])}** (chance 0.5, "
  f"p = {q6['roc_auc_of_p_malicious']['p']:.2e}, "
  f"{q6['roc_auc_of_p_malicious']['attacker_client_rounds']} attacker and "
  f"{q6['roc_auc_of_p_malicious']['honest_client_rounds']} honest client-rounds)")
sepm = q6["malicious_probability_separation"]
w(f"- P(malicious): honest {num(sepm['honest_mean'])} vs attacker {num(sepm['attacker_mean'])}, "
  f"Cohen's d = {sgn(sepm['cohens_d'], 3)}")
w(f"- Operating-point client-level F1: {num(q6['operating_point_f1_mean'])} "
  f"({num(q6['operating_point_f1_mean_with_zero_for_silent'])} with 0 for silent detectors)")
w(f"- Mean client-level accuracy {num(q6['mean_accuracy'])} against a flag-nobody baseline of "
  f"{num(q6['flag_nobody_baseline_accuracy'])}; above it in "
  f"{q6['configurations_beating_the_flag_nobody_baseline_pct']:.1f}% of configurations")
w(f"- Silent in {q6['silent_detector_configurations']} primary configurations")
w()

out = ROOT / "results/p17/analysis/ANALYSIS.md"
out.write_text("\n".join(L) + "\n")
print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} KB, {len(L)} lines)")
