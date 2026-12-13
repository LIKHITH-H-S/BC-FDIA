# Step 11 — Final evidence / ablation audit

Analysis-only. No experiment was run; no result file, model, threshold, scenario or evaluation
definition was modified. The 312-configuration experiment is frozen.

Sources: `results/p17/matrix/` (312 runs, 1,248 method runs), `results/p17/analysis/analysis.json`,
`results/p17/analysis/evidence_audit.json`, and every historical artifact tree under `results/`.

---

## 1. The final frozen architecture

| Component | Final definition (Steps 1–5) |
|---|---|
| Trust | `T_k = 1/(1+D_k)`, `D_k = mean(|V_i − 230|)` over the client's **own local training records** |
| Similarity | 5-round rolling pairwise cosine over `ΔW` |
| Graph | dynamic weighted client graph, eligibility `>= 0.30` inclusive, per-source `top-K = min(4, K−1)` |
| GNN | client-level 2-layer edge-weighted GCN on exactly 3 node features `[T_k, ‖ΔW_k‖₂, recent_similarity_k]` |
| Aggregation | `S_k = T_k(1 − P_k)`, `α_k = S_k / Σ_j S_j` — no `n_k`, no cap, no hard exclusion |

### What each of the four final methods actually wires

| Method | Trust | Rolling cosine | Graph | GNN | Aggregation |
|---|---|---|---|---|---|
| Centralized MLP | — | — | — | — | none (one model on the pooled client data) |
| Standard FedAvg | — | — | — | — | `α_k = n_k/Σn_j` — **no decider is constructed at all** |
| FedAvg + Trust | voltage | — | — | — | `α_k = T_k/ΣT_j` |
| Full Proposed | voltage | ✓ | ✓ | 3-feature | `S_k = T_k(1−P_k)`, `α_k = S_k/ΣS_j` |

Verified in `p17_eval4.run_federated`: `fedavg` builds `hooks=[], decider=None`; `fedavg_trust`
sets `voltage_trust=True, rolling_similarity=False, client_gnn=False, trust_only=True`; `proposed`
sets `voltage_trust=True, rolling_similarity=True, client_gnn=True`.

---

## 2. Valid ablations — there are exactly two steps, and the second is a bundle

The four-method ladder is not a component ablation. It is a **two-step** ladder, and only the first
step isolates a single component.

### Step 1 — voltage trust (VALID, single component)

`FedAvg + Trust − Standard FedAvg`, 276 primary configurations, balanced scope:

| Metric | Mean Δ | Median Δ | Better | Tied | Worse | Wilcoxon p | Cliff's δ |
|---|---|---|---|---|---|---|---|
| Accuracy | +0.0098 | +0.0033 | 51.8% | 19.6% | 28.6% | 3.31e−07 | +0.232 |
| Precision | +0.0139 | +0.0000 | 37.0% | 24.6% | 38.4% | **0.677** | −0.014 |
| Recall | −0.0022 | +0.0000 | 46.0% | 17.8% | 36.2% | **0.103** | +0.098 |
| F1 | **+0.0092** | +0.0029 | 55.1% | 12.3% | 32.6% | 6.19e−06 | +0.225 |

Cell level (92 units, three seeds collapsed): F1 **+0.0092, 95% CI [+0.0050, +0.0135]**, p = 6.6e−05.

**Confound to state in the paper:** the signal and the weighting rule change together. A client
cannot be weighted by trust unless trust exists, so this is the smallest step the architecture
admits — not a pure signal swap with the rule held fixed.

### Step 2 — the detection subsystem (VALID, but a BUNDLE of four components)

`Full Proposed − FedAvg + Trust`:

| Metric | Mean Δ | Median Δ | Better | Tied | Worse | Wilcoxon p | Cliff's δ |
|---|---|---|---|---|---|---|---|
| Accuracy | +0.0170 | +0.0033 | 59.1% | 14.9% | 26.1% | 4.27e−15 | +0.330 |
| Precision | **−0.0112** | −0.0008 | 26.4% | 13.8% | **59.8%** | 1.02e−13 | −0.333 |
| Recall | +0.0420 | +0.0067 | 54.3% | 17.0% | 28.6% | 2.43e−13 | +0.257 |
| F1 | **+0.0320** | +0.0051 | 59.4% | 11.6% | 29.0% | 3.31e−14 | +0.304 |

Cell level: F1 **+0.0320, 95% CI [+0.0217, +0.0422]**, p = 2.7e−07.

**What moves together:** the rolling cosine, the dynamic graph, the 3-feature GNN and the `(1 − P_k)`
factor. Nothing in the frozen experiment separates them.

### Arithmetic decomposition of the total

`Proposed − FedAvg` on F1 = **+0.0412**, which splits exactly (means are linear):

| Step | ΔF1 | Share |
|---|---|---|
| Step 1 — voltage trust alone | +0.0092 | 22.4% |
| Step 2 — detection bundle | +0.0320 | 77.6% |
| **Total** | **+0.0412** | 100% |

This is arithmetic, **not** an interaction analysis. It does not show the components are independent,
and it does not attribute the 77.6% to any one of the four components inside the bundle.

### Not isolated by any valid experiment

- the **5-round rolling cosine** on its own — no run uses the final graph and GNN with a
  single-round or differently-windowed similarity
- the **dynamic graph** on its own — no run varies the 0.30 eligibility threshold or the
  `top-K = min(4, K−1)` rule inside the final architecture
- the **3-feature GNN** on its own — no run replaces `P_k` with a constant, a random value or a
  non-graph classifier while holding everything else fixed
- the **aggregation rule** separately from the signals it consumes
- any **leave-one-component-out** variant of the final architecture

---

## 3. Invalid / superseded historical experiments

Every component below was replaced in Steps 1–5. Any result that used one is
**`historical / superseded / not valid for final ablation`**.

| Component | Superseded version used by the historical runs |
|---|---|
| Trust | update-deviation `1/(1+d)` on the median update distance, plus robust z/MAD, trust memory (α = 0.7), trust variance, stability, reliability, and threshold-based exclusion |
| Similarity | cosine inside the coordination detector, with no rolling window |
| Graph | fixed `similarity > 0.8`, or `median + κ·MAD`, inside the coordination detector |
| GNN | 12-feature GNN (G8 on P3 indicators, or G7 with the coordination features zeroed) |
| Aggregation | `a_k = 1[k∈S] · min(n_k, 2·median_j n_j) · trust_k · (1 − p_k)`, normalised over the surviving set, with hard exclusion and a weight cap |

### Catalogue

| Artifact | Runs | Architecture | Trust | Similarity / graph | GNN | Aggregation | Dataset / split | Scenarios | K | Partition | Seeds | Test held out correctly | Compatible with final? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `results/p5/index/main.jsonl` | 1,280 | M1–M8 ladder | update-deviation, memory, variance | detector cosine, `>0.8` / `median+κ·MAD` | 12-feature G7/G8 | capped + hard exclusion | 700/150/150, same 1,000 records | A_single, B_independent, C_coordinated, C_sub, D_on_off, E_stealthy, clean | 10 | iid, non_iid | 100–104 | yes (`role: test`) | **No — superseded** |
| `results/p5/index/loo.jsonl` | 310 | **leave-one-out of M8** | as above | as above | as above | as above | same | all six attacked + F_majority | 10 | iid, non_iid | 100–104 | yes | **No — superseded** |
| `results/p5/index/scale.jsonl` | 240 | M1–M8 | as above | as above | as above | as above | same | six | 20 | iid | 100–104 | yes | **No — superseded** |
| `results/p5/index/majority.jsonl` | 190 | M1–M8 | as above | as above | as above | as above | same | F_majority, clean | 5, 10 | iid | 100–104 | yes | **No — superseded** |
| `results/p5/index/shifted.jsonl` | 480 | M1–M8 | as above | as above | as above | as above | same, **shifted test** | six | 10 | iid, non_iid | 105–109 | yes (`role: shifted_test`) | **No — superseded** |
| `results/p5/index/sensitivity.jsonl` | 70 | M8 hyperparameter sweep | α = 0.5/0.9, κ = 2.5/3.5, variance_window = 10, log_base, π | as above | 12-feature | as above | same | C_coordinated, D_on_off | 10 | iid | 100–104 | yes | **No — sweeps parameters that no longer exist** |
| `results/p4/*` (GNN training) | — | 12-feature GNN | old | old graph | **12-feature** | — | P4 training graphs | — | — | — | 0–29 train, 30–39 val | yes | **No — checkpoint not interchangeable** |
| `results/p3/*` | 8 dirs | coordination detector | old | peeling, 4 conditions, persistence | — | — | same | seven | 10 | iid | 100 | n/a (detector study) | **No — superseded detector** |
| `results/p2/*` | 7 dirs | trust engine | **update-deviation** | — | — | — | same | seven | 10 | iid | 100 | n/a (trust study) | **No — superseded trust** |
| `results/p1/*`, `results/runs/*` | 4 + 18 dirs | P0/P1 baseline runs | none / old | — | — | FedAvg or old | same | clean + six | 5, 10, 20 | iid, non_iid | 100 | n/a | **No — pre-dates the final architecture** |
| `results/p6/*` | 49 files | hash-linked ledger | — | — | — | — | over P5 runs | — | — | — | — | n/a | Ledger only — **no ML claim** |
| `results/p14/evaluation_metrics.json` | derived from **2,570 P5 runs** | M8 "Combined Proposed Model" | old | old | 12-feature | old | same | all | 10, 20, 5 | both | 100–109 | yes | **No — superseded** ⚠ see §7 |
| `results/diagnostics/demo_graph*.json` | 2 | graph diagnostic | — | **`similarity > 0.8`** | — | — | demo | demo | 5 | iid | demo | n/a | **No — old threshold** |

### Artifacts that *are* on the final architecture

| Artifact | What it is | Valid for the final paper? |
|---|---|---|
| `results/p17/matrix/` (312 runs) | the frozen four-method experiment | **Yes — this is the experiment** |
| `results/p17/analysis/` | Step-10 analysis derived from it | **Yes** |
| `results/p16/gnn3/` | the 3-feature GNN: `in_features: 3`, `features: ["trust","update_norm","recent_similarity"]`, trained on 135,000 nodes / 34,200 malicious, best epoch 25, threshold `p_thr = 0.60777` selected on validation | **Yes — as training provenance, not as an ablation** |
| `results/p17/four_methods/comparison.json` | the Step-6 single configuration (A_single, K = 10, iid, seed 100) | Architecture-valid but **superseded in scope** by the 312 matrix — do not quote it as a separate result |
| `results/p17/calibration/` | per-(K, partition) thresholds calibrated on honest-only data | **Yes — as protocol provenance** |

One useful independent cross-check: the GNN's held-out **validation** ROC AUC in
`results/p16/gnn3/training.json` is **0.7261**, and the ROC AUC recomputed from the 106,200 live
client-rounds of the frozen matrix is **0.7286**. Two different data paths, consistent to 0.003.

---

## 4. Final evidence matrix

| Claim | Evidence available | Valid for final paper? | Reason |
|---|---|---|---|
| **Proposed > FedAvg** | 276 paired configurations; ΔF1 +0.0412, median +0.0076, better in 62.3%, worse in 31.2%; cell-level 95% CI [+0.0285, +0.0538], p = 1.7e−07 | **Yes — direct** | Same configuration, same records, same split, same attack realisation, same attacker ids, one shared test-set digest; only the aggregation rule differs |
| **Proposed > FedAvg + Trust** | 276 paired configurations; ΔF1 +0.0320, median +0.0051, better in 59.4%; cell-level CI [+0.0217, +0.0422], p = 2.7e−07 | **Yes — direct** | Same protocol; the only difference is the detection subsystem and the `(1−P_k)` factor |
| **Trust contributes** | Step 1: ΔF1 +0.0092, CI [+0.0050, +0.0135], p = 6.6e−05; better in 55.1%, tied in 12.3% | **Yes — direct, but small and narrow** | The one genuine single-component ablation in the final architecture. State the effect size (≈ 1 F1 point, 22% of the total gain) and the signal/rule confound. **No** effect on precision (p = 0.68) or recall (p = 0.10) |
| **Rolling cosine graph contributes** | No experiment isolates it. Only mechanism-level observations: 126,733 selected edges, median cosine 0.4600, **0 below 0.30**; attacker degree 3.11 vs honest 2.62 in `C_coordinated`; attacker degree 0.126 in `A_single` | **No — not as a component claim** | Nothing varies the window, the threshold or top-K. Report the graph's *measured behaviour* descriptively, and attribute performance only to the bundle |
| **GNN contributes** | Only inside the bundle (Step 2, ΔF1 +0.0320). Separately: ROC AUC of `P(malicious)` = 0.7286 over 29,340 attacker vs 76,860 honest client-rounds; `P` honest 0.351 vs attacker 0.570, Cohen's d = −1.14 | **Partly** — **yes** for "the GNN discriminates clients", **no** for "the GNN causes the record-level gain" | The discrimination claim is directly measured. The performance-attribution claim would require a run with `P_k` neutralised, which does not exist |
| **Trust-aware aggregation contributes** | Step 1 changes `n_k → T_k`; Step 2 changes `T_k → T_k(1−P_k)`. Both positive. Σα = 1 verified in all 117,000 client-rounds; 2,116 attacker client-rounds (7.2%) received exactly zero weight and **zero honest client-rounds ever did** | **Yes — direct for the rule as a whole** | Both steps are changes of the weighting rule and both are measured. It does **not** separate the rule from the signals it consumes |
| **Robustness to attacker fraction** | Mean F1 at 20/30/40%: Proposed 0.7402 → 0.7420 → **0.7452** (+0.0050); FedAvg 0.7128 → 0.6697 (−0.0431); FedAvg+Trust 0.7201 → 0.6829 (−0.0372); Centralized 0.7516 → 0.7176 (−0.0340). 216 configurations across three swept scenarios × 4 K × 2 partitions × 3 seeds | **Yes — direct, and the strongest result in the matrix** | A designed dimension of the matrix, swept with everything else held fixed. Proposed is the only method that does not decay |
| **Robustness to non-IID** | 138 IID vs 138 non-IID; paired within (scenario, fraction, K, seed): Proposed ΔF1 +0.0067 (median +0.0003, degraded in 48.6%); advantage over both federated baselines holds in both partitions | **Yes — direct, as insensitivity** | Properly paired. Claim "least partition-sensitive of the federated methods", not "improves under non-IID" |
| **Client-level malicious attribution** | 276 configurations, client-round unit: accuracy 0.7802 ± 0.1077, precision 0.6773, recall 0.4797, F1 0.5100 (0.4841 under the zero convention); ROC AUC 0.7286; above a flag-nobody baseline (0.7145) in **74.3%** of configurations; **silent in 14 (5.1%)**; F1 0.8357 in `A_single` down to 0.1514 in `C_sub` | **Yes — direct, with the limits stated** | Measured on held-out live runs with labels attached after the run. Must be reported as a client-level metric, never merged with record-level FDIA metrics, and must carry the silent-detector count and the scenario spread |

---

## 5. Rulings on the seven candidate statements

| # | Statement | Ruling | Evidence type | What the wording must be |
|---|---|---|---|---|
| 1 | Proposed improves over Standard FedAvg | **Supported** | Direct | "improves mean F1 by 0.041 (95% CI 0.029–0.054), better in 62.3% of 276 configurations" |
| 2 | Proposed improves over FedAvg + Trust | **Supported** | Direct | "by 0.032 (CI 0.022–0.042), better in 59.4%" — and note the trade: precision −0.011, recall +0.042 |
| 3 | Proposed is comparable to centralized MLP | **Supported only as a bounded difference** | Direct measurement, but **not** a formal equivalence test | "the paired difference in F1 is +0.0008 with a 95% interval of [−0.0123, +0.0139] over 92 cells, i.e. within ±0.014 F1." **Never** "no significant difference, therefore equivalent" — the per-configuration median is −0.0118 and Proposed is worse in 65.6% of configurations. The accurate framing is: Proposed *matches the centralized ceiling on average while never falling below F1 0.50, whereas the centralized model's floor is 0.4058* |
| 4 | Proposed is particularly robust to increasing attacker fraction | **Supported** | Direct | "the only method whose F1 does not decay from 20% to 40% attackers (+0.0050 against −0.034 to −0.043 for the others)" |
| 5 | Proposed has limitations under coordinated / stealthy attacks | **Supported** | Direct | "loses to both federated baselines in `C_coordinated`, `C_sub` and `E_stealthy`, and is the worst of the four in `E_stealthy` (0.7513 vs 0.7799 centralized); client-level F1 falls to 0.15 against coordinated attackers" |
| 6 | GNN provides moderate client-level discrimination | **Supported** | Direct | "ROC AUC 0.7286, well above chance but far from reliable; at its operating point it beats a flag-nobody baseline in only 74.3% of configurations and is silent in 5.1%" |
| 7 | Coordinated attackers can appear highly similar in the client graph | **Supported as a measurement; the link to the failure is a hypothesis** | Measurement + **hypothesis** | Measured: in `C_coordinated` attacker mean degree is **3.110** against an overall 2.624, and in `C_sub` 2.798 against 2.520 — attackers are *better* connected than average, unlike `A_single` where attacker degree is 0.126. That coordinated attackers' mutual similarity is *why* the GNN fails there is a **plausible mechanism, not a tested one**: no experiment manipulates graph connectivity while holding the attack fixed |

---

## 6. Claims that must NOT be made

1. **"The GNN contributes X to detection performance."** No run neutralises `P_k`. Only the
   four-component bundle is measured.
2. **"The rolling 5-round window improves over single-round similarity."** No run varies the window.
3. **"The 0.30 eligibility threshold is optimal"** — or that any threshold or `top-K` value is
   tuned, justified empirically, or better than an alternative. Nothing varies them.
4. **"Each component contributes independently"**, or any per-component percentage beyond the two
   measured steps. The 22.4% / 77.6% split is arithmetic over two steps, not five component effects.
5. **"Proposed outperforms the centralized MLP."** It does not: median −0.0118, worse in 65.6%,
   cell-level p = 0.33.
6. **"Proposed is the best method overall."** It is the best *federated* method. The centralized
   model matches or exceeds it on typical F1, and Proposed loses in four of six scenarios.
7. **"Performance degrades systematically as attackers approach a majority."** It does not:
   Spearman ρ = **−0.021**, p = 0.72 across all 312 configurations. At a constant 60% attacker share
   the client-level F1 runs 0.6921 (3/5), 0.2437 (6/10), 0.0694 (9/15), 0.0411 (12/20) — the effect
   tracks **K**, not the share. Only 2 of 36 stress configurations collapse to F1 = 0.
8. **"The attacker majority breaks FDIA detection."** Record-level F1 in the 36 degenerate
   configurations is 0.756–0.779 for all four methods — barely different from primary. What degrades
   is *client attribution*, not *record detection*.
9. **Any claim resting on the M1–M8 ladder, the leave-one-out family, the sensitivity sweep, the
   12-feature GNN or the P14 dashboard metrics** as evidence about the final architecture.
10. **"Trust and the GNN are validated against coordinated attacks."** Both are weakest exactly
    there.
11. **"Proposed converges by round 30."** The best round averages 25.1 of 30 and was the last round
    in only 10.5% of configurations. Say "improves monotonically and is still plateauing at round 30".
12. **Causal language for `S_k` → `α_k`.** Their correlation is exactly +1.0000 because
    `α_k = S_k/ΣS_j` is the normalisation — an identity, not a finding.

---

## 7. ⚠ Reporting risk: the dashboard and the final experiment are two different architectures

`results/p14/evaluation_metrics.json` — which feeds the dashboard's Research Evaluation page — is
derived from the **2,570 stored P5 runs**, i.e. the superseded M8 architecture (`combined_model.key
= "M8"`, components listed as "trust scoring, coordination detection, GNN client classification,
trust-aware aggregation"). Its record-level numbers (e.g. M1 accuracy 0.7784, F1 0.7274) are **not**
the frozen experiment's numbers.

This is not a defect in either artifact — the dashboard was built in Phase 14 and the architecture
was finalised afterwards — but presenting both without saying so would be misleading. Before the
paper or the viva, pick one:

- **(a) [REC]** Label the dashboard page explicitly as the *earlier* architecture's evaluation, and
  quote the paper's numbers only from `results/p17/`; or
- **(b)** Rebuild the dashboard's evaluation page from `results/p17/matrix/`, which is a new build
  step and a change to a frozen Phase-14 artifact, so it needs your decision, not mine.

I have changed nothing.

---

## 8. Recommended final paper result structure

1. **Experimental protocol** — 1,000 unique records, fixed 700/150/150 split, one shared held-out
   test set verified by a single SHA-256 digest across all four methods; 13 scenario/fraction cells ×
   4 client counts × 2 partitions × 3 seeds = 312 configurations × 4 methods = 1,248 runs;
   30 federated rounds; degeneracy rule `attacker_count > K/2` stated up front with 276 primary /
   36 stress.
2. **Main comparison (Table 1)** — the four methods' accuracy, precision, recall, F1 as
   mean ± sd over the 276 primary configurations, with min/median/max for F1. Lead with the fact
   that Proposed has the tightest spread (sd 0.052) and the highest federated mean.
3. **Paired analysis (Table 2)** — the three paired contrasts with mean, median, win/tie/loss,
   Wilcoxon p, effect size, **and the non-independence caveat in the caption**, plus the cell-level
   intervals.
4. **Ablation (Table 3) — only two rows.** Voltage trust (+0.0092) and the detection bundle
   (+0.0320), with an explicit note that the bundle is not decomposable in this experiment. Do not
   draw a five-row component table.
5. **Robustness (Figure 1)** — F1 against attacker fraction, four lines. This is the paper's
   strongest figure: three decaying lines and one flat one.
6. **Robustness (Table 4)** — client count K = 5/10/15/20 and IID vs non-IID, with the
   non-monotonicity and the K = 20 degradation stated rather than smoothed.
7. **Client-level attribution (Table 5)** — a *separate* table, clearly marked client-round unit:
   ROC AUC 0.7286, operating-point metrics, the flag-nobody baseline, the silent-detector count, and
   the per-scenario spread from 0.8357 to 0.1514.
8. **Mechanism (Table 6, descriptive)** — T / P / S / α for honest vs attacker client-rounds with
   Cohen's d, the 7.2% of attacker client-rounds zero-weighted against 0% of honest ones, and the
   graph degree figures including the coordinated-attacker clustering.
9. **Convergence (Figure 2)** — the three federated 30-round validation curves, with the centralized
   60-epoch curve on its own axis and the "still plateauing" caveat.
10. **Degenerate stress analysis** — a clearly labelled subsection: record-level detection is barely
    affected, client attribution degrades with K rather than with the attacker share, 2 of 36
    collapse.
11. **Limitations** — one dataset of 1,000 records and one fixed split (so configurations are not
    independent); the bundle is not decomposed; no component sweep for the window, threshold or
    top-K; losses in four of six scenarios; the centralized ceiling is not beaten; trust is a static
    per-client prior, not a dynamic signal.
12. **Threats to validity** — the single shared test split; three seeds; the GNN trained on graphs
    from the same data generator; the calibration-on-honest-data assumption.

## 9. Recommended viva / presentation structure

| Slide | Content | The one-line answer to have ready |
|---|---|---|
| 1 | Problem and the four methods, one diagram | "Four methods, one protocol, 1,248 runs." |
| 2 | Protocol and fairness: one test digest, attacker ids identical across methods, labels attached after the run | "Comparability is proved by a hash, not asserted." |
| 3 | Table 1 — the main comparison | "Best federated method; tightest variance of the four." |
| 4 | **Figure 1 — F1 vs attacker fraction** | "This is the contribution: the others decay, we don't." |
| 5 | Ablation, two rows only | "Trust is a fifth of the gain; the detection subsystem is the rest — and this experiment cannot split that subsystem further." |
| 6 | Client-level attribution, separate unit | "AUC 0.73 — real but moderate. Not a reliable accuser." |
| 7 | **Where it fails**, said first rather than extracted | "Coordinated and stealthy attacks, and K = 20. Coordinated attackers are the *best*-connected nodes in our graph." |
| 8 | Centralized comparison | "We match the centralized ceiling within ±0.014 F1 without pooling the data — we do not beat it." |
| 9 | Stress analysis | "A 60% attacker majority barely touches record detection; it breaks client attribution, and with K, not with the share." |
| 10 | Limitations and next work | "One dataset, one split, three seeds; the bundle needs a real component sweep next." |

**Anticipated questions and the honest answer:**

- *"Which component matters most?"* → "I can only say the detection subsystem accounts for 78% of
  the gain and voltage trust for 22%. Splitting the subsystem needs four more ablation runs that
  this experiment does not contain."
- *"Why not beat the centralized model?"* → "It sees all 700 training records at once. Matching it
  within ±0.014 F1 while keeping data on the clients is the result; beating it would be surprising."
- *"Is your GNN actually working?"* → "It ranks attackers above honest clients at AUC 0.73 and
  zeroes 7.2% of attacker rounds while never zeroing an honest one. It is also silent in 5% of
  configurations and near-blind to coordinated attackers. Both are true."
- *"Does it break when attackers are the majority?"* → "Record-level detection does not. Client
  attribution does — but driven by client count, not by the attacker share: ρ = −0.02 across 312
  configurations."
