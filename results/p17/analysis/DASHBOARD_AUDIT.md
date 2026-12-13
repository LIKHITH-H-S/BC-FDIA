# Step 12 — Dashboard evidence reconciliation audit

Audit and planning only. Nothing was changed: no experiment rerun, no frozen artifact modified, no
architecture, threshold, scenario, split, seed or evaluation definition touched. No dashboard file
was edited.

---

## 1. Dashboard artifact inventory

The dashboard is **three surfaces, not one**. Two HTML entries build from `dashboard/vite.config.js`
(`main.html`, `eval.html`) plus a launcher (`index.html`), and `main.html` hosts two distinct sets of
pages.

| # | Surface | Entry | Pages | Data path | Architecture |
|---|---|---|---|---|---|
| 1 | **Demonstration flow** (the primary, examiner-facing path) | `main.html` → `src/main/App.jsx` | `demo/pages/`: Overview, ClientInput, Training, TrustGnn, Aggregation, Blockchain, FinalResult (7) | `POST /api/demo/run` → `/api/demo/runs/{token}/*` | **FINAL** — runs the live finalized pipeline through `fdia.pipeline.p9_demo` |
| 2 | **Stored-run research views** (`/stored/*`, reachable but off the demo path) | same entry | `main/pages/`: Overview, Workflow, Rounds, Trust, Coordination, Gnn, Decision, Blockchain, WhatIf (9) | `/api/runs/{set}/{run_id}/*`, `/api/evaluation/*`, `POST /api/whatif` | **SUPERSEDED (P5/M8 + P6)** |
| 3 | **Evaluation dashboard** | `eval.html` → `src/eval/App.jsx` | `eval/pages/Performance.jsx` (1) | `/api/evaluation/metrics` | **SUPERSEDED (P14 over P5/M8)** |

The API's own module docstring states it: *"Read-only FastAPI adapter over the generated P5 and P6
artifacts (P7)."* The only exception is `/api/demo/*`, which the demo module documents as the one
place a computation is started rather than an artifact read.

**This is wider than the known issue.** Step 11 flagged the Research Evaluation page. In fact
**surface 2 — nine more pages — is also entirely P5/M8.** Surface 1 is architecturally current but
is a *live demonstration*, not the frozen experiment: its runs live in memory, are never written
under `results/`, never enter the P5 index, and every response carries
`stored_as_research_result: false`.

### What the evaluation page displays today

From `results/p14/evaluation_metrics.json`, `combined_model.key = "M8"`, pooled over **355 stored
P5 runs** (106,500 records):

| Metric | Displayed now (P5/M8) | Frozen final (P17 Proposed, 276 primary, balanced) |
|---|---|---|
| Accuracy | 78.86% | 78.95% macro mean · 78.95% pooled micro |
| Precision | 94.57% | 95.18% macro mean · 94.96% pooled micro |
| Recall | 61.25% | 61.14% macro mean · 61.14% pooled micro |
| F1 | 74.34% | 74.14% macro mean · 74.39% pooled micro |
| Confusion | tp 32,614 · fp 1,873 · fn 20,636 · tn 51,377 | tp 25,311 · fp 1,342 · fn 16,089 · tn 40,058 |

**The numbers barely move — ≤ 0.4 percentage points.** Say this out loud so it is not discovered
mid-viva: the reconciliation is about **provenance and traceability**, not about correcting a wrong
figure. The agreement is also **coincidental, not equivalence**: the two pools differ in
architecture, in run count (355 vs 276), in client-count mix (P5 mostly K = 10; P17 K = 5/10/15/20),
in seeds (100–104 vs 100–102) and in scenario mix (P5 includes a `clean` cell; P17 does not). Two
different experiments landing on similar aggregates is not a reason to treat one as the other.

One genuine quality difference: P14's confusion counts are **reconstructed** per run from stored
precision and recall against a fixed support, then validated against the run's own accuracy with
runs failing the tolerance check excluded. P17 **stores the counts directly**.

---

## 2. Source-to-final-result mapping table

Classification: **[D]** directly available from P17 · **[d]** derivable from P17 without rerunning ·
**[P5]** available only from superseded P5 · **[X]** `NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT /
DATA GENERATION`

| Dashboard element | Current source | Architecture | Final authoritative source | Can replace exactly? | Notes |
|---|---|---|---|---|---|
| **Method comparison** | `/api/evaluation/summary`, `/api/evaluation/methods` → `results/p5/analysis/method_summary.csv` (M1–M8) | P5/M8 | **[D]** `analysis.json → A_overall_magenta`¹ `A_overall_primary.methods` (4 methods) | **No — different method set.** The 8-row M1–M8 ladder has no final equivalent; the final comparison is 4 methods | The 8-row table must be retired, not translated. Rows M3–M7 are superseded intermediate rungs |
| **Accuracy** | `/api/evaluation/metrics` (M8 pooled) | P14/P5 | **[D]** `A_overall_primary.methods[*].accuracy` + `pooled_counts[*].micro_accuracy` | **Yes (metric), no (value)** | 78.86% → 78.95%. Decide macro-mean-over-configurations or pooled-micro and label it; do not show one as the other |
| **Precision** | same | P14/P5 | **[D]** same | Yes / value changes | 94.57% → 95.18% macro |
| **Recall** | same | P14/P5 | **[D]** same | Yes / value changes | 61.25% → 61.14% macro |
| **F1** | same | P14/P5 | **[D]** same | Yes / value changes | 74.34% → 74.14% macro. Also newly available: sd, min, median, max |
| **Confusion matrix** | same (counts **reconstructed** from precision/recall + fixed support, tolerance-checked) | P14/P5 | **[D]** `methods[*].test.scopes[*].confusion`, stored counts, per configuration and per scope | **Yes — and with better provenance** | Pooling is an explicit sum; no reconstruction and no excluded runs |
| **Paired differences** | `/api/evaluation/paired` → `results/p5/analysis/paired.json` (Wilcoxon + Holm over 5 comparisons) | P5/M8 | **[d]** `analysis.json → B_pairwise` (3 contrasts, configuration and cell level) + `evidence_audit.json` (the 2 ablation steps) | **No — different comparison set** | Already computed in Step 10/11. The final set is 3 contrasts + 2 ablation steps, not 5 M-ladder comparisons. The non-independence caveat must travel with it |
| **Attacker-fraction analysis** | `/api/evaluation/scenarios` (fractions 0.10/0.20/0.30/0.40) | P5/M8 | **[D]** `C_scenario.by_fraction_pooled_over_swept_scenarios` and `by_scenario_and_fraction` (0.20/0.30/0.40) | **Partly** | **The 0.10 fraction is [X]** — P17 does not sweep it. The final page must show three fractions, not four |
| **K analysis** | `/api/evaluation/scale` (K = 20) plus main (K = 10) and majority (K = 5) across three separate families | P5/M8 | **[D]** `D_client_count` — K = 5/10/15/20 in one design | **Yes — and strictly better** | One coherent sweep instead of three families with different cell mixes |
| **IID / non-IID analysis** | `/api/evaluation/partitions` → `comparison_main.csv` | P5/M8 | **[D]** `E_partition.by_partition` + `paired_within_configuration_f1` (138 pairs) | **Yes — and better** | The final version is paired within (scenario, fraction, K, seed); the P5 version is not |
| **GNN client-level metrics** | `/api/evaluation/gnn` + `/stored` Gnn page (`GNN node metrics`, `Confusion matrix (all rounds)`, **`M7 vs M8 across the whole main test set`**) | P5, **12-feature** G7/G8 | **[D]** `methods.proposed.gnn_client_level` per configuration + `F_gnn` | **Metrics yes; the M7-vs-M8 panel is [X] and must be retired** | M7/M8 are two 12-feature variants; neither exists now. The final page must carry the silent-detector count (14, 5.1%) and the undefined-precision cases |
| **Malicious probability** | `/api/runs/{set}/{run}/gnn` — `p_k per client across rounds` | P5, 12-feature | **[D]** `methods.proposed.client_rounds[].clients[].p_malicious` — 30 rounds × K | **Yes, for Proposed only** | No other final method produces `P_k` by construction |
| **Trust** | `/stored` Trust page — `T_cur`, `T_mem`, `z`, variance, stability, reliability, `T_min` exclusion | P5, **update-deviation trust** | **[D]** for `T` only: `client_rounds[].clients[].T` (voltage trust) | **No — five of the six series no longer exist** | `T_cur/T_mem/z/variance/stability/reliability` are **[X] and must be retired, not rebuilt**. Note for the final page: voltage `T` is **constant across all 30 rounds** (0.08757–0.08807), so a per-round trust chart is flat by construction — present it as a per-client bar, not a trend |
| **Aggregation weights** | `/stored` Decision page — per-round weight table, `n_k`, `n_effective`, cap, `Excluded clients per round` | P5, capped + hard exclusion | **[D]** Proposed: `client_rounds` gives `T`, `p_malicious`, `S_k`, `alpha_k` for all 30 rounds × K | **Proposed yes. Other methods: [X]** | P17 stores only `weights_last_round` for `fedavg` and `fedavg_trust` — **per-round weights for those two are NOT RECONSTRUCTABLE WITHOUT A NEW EXPERIMENT**. Exclusion and cap columns do not exist in the final rule and must be retired |
| **Graph visualization** | `/stored` Coordination page — per-round graph, `Edges and dense groups per round`, peeling indicators | P5, **`similarity > 0.8`** / `median + κ·MAD` | **[D]** `methods.proposed.graph_rounds` — selected edges with cosine weights, per-client degree, `top_k`, `min_similarity`, 30 rounds | **Edges/degree yes. Dense groups and coordination indicators are [X]** | The coordination detector is gone. Also **[X]**: the eligible-but-unselected pairs are not stored, so a full K×K similarity matrix cannot be drawn from P17 — only the selected sub-graph |
| **Validation trend** | `/stored` Rounds page — one stored run's round history | P5/M8 | **[D]** `methods[*].rounds[].validation` — 30 rounds × 3 federated methods, plus 60 epochs for centralized | **Yes — and better** | All four methods on one chart becomes possible for the first time. Centralized is 60 epochs, so it needs its own axis |
| **Blockchain audit / integrity** | `/stored` Blockchain page → `/api/runs/.../ledger`, `/ledger/verification`, `/ledger/tamper` (P6 over P5 runs); **and** the demo Blockchain page (live, final architecture) | P6 over P5 | **[X] from P17** | **No** | **All 312 runs store `ledger: null`** by design, with the recorded note that no ledger is built for a matrix run. Two legitimate routes, neither requiring a rerun: (a) keep the P6 ledger view, labelled as built over the earlier runs — the hash-linking design is architecture-independent; (b) use the **live demo** ledger, which is the final architecture and includes the tamper demonstration. **[REC]** do both: demo for the live proof, P6 for the 49-artifact scale evidence |
| **Scenario-level results** | `/api/evaluation/scenarios` → `comparison_main.csv` (7 scenarios incl. `clean`) | P5/M8 | **[D]** `C_scenario.by_scenario` (6 attacked scenarios) | **Partly** | **The `clean` scenario is [X]** — P17 contains no no-attack cell. A clean baseline row cannot be shown on the final page |
| *Ablation / leave-one-out* | `/api/evaluation/ablation` → `comparison_loo.csv`, 5 LOO variants, 310 runs | P5/M8 | **[d]** only the 2-step ladder from `evidence_audit.json` | **No** | **[P5] — retire.** Every removed component (`memory`, `variance`, `coordination`, `gnn`, `coord_features`) no longer exists. The final page may show two rows only |
| *Sensitivity sweep* | `/api/evaluation/sensitivity`, 70 runs (α, κ, π, variance_window, log_base) | P5/M8 | — | **No** | **[P5] — retire.** Every swept parameter was deleted in Steps 1–5 |
| *Coordination metrics* | `/api/evaluation/coordination` | P5/M8 | — | **No** | **[P5] — retire.** The detector is not in the live path |
| *Shifted-test results* | `/api/evaluation/shifted`, 480 runs, seeds 105–109 | P5/M8 | — | **[X]** | P17 has no shifted-test family. A distribution-shift claim cannot be made from the final experiment |
| *Reproducibility* (220/220 byte-identical) | `/api/evaluation/summary → reproducibility` | P5/M8 | **[X] as a P17 statement** | **No** | Keep as **[P5]** evidence, labelled. P17 has deterministic ids, atomic writes and resume, but no reproduction study was run over it |
| *Run index / facets* (2,570 rows) | `/api/runs`, `/api/runs/facets` | P5/M8 | **[d]** 312 runs via `load_runs()` | Structurally yes | A final run browser is buildable; it is a different index with different fields |
| *WhatIf* | `POST /api/whatif` — recomputes `a_k = n_eff · T · (1−p)` with exclusion/cap over a stored P5 round | P5/M8 | **[d]** the final rule `S_k = T(1−P)`, `α = S/ΣS` over `client_rounds` | **No — the rule differs** | Rebuildable against the final rule without any rerun, because `T` and `P` are stored per client per round. Exclusion and cap controls must go |
| *Findings* | `/api/evaluation/findings` | P5/M8 | **[d]** Step 10/11 conclusions | No | **[P5] — retire**; the final findings are in `analysis.json → K_conclusion` with the Step-11 rulings |

¹ typo guard: the key is `A_overall_primary`.

---

## 3. P5-only dashboard elements (must be retired or labelled, never translated)

1. M1–M8 method comparison (8 rows)
2. Leave-one-out ablation (5 variants, 310 runs)
3. Sensitivity sweep (α, κ, π, variance_window, log_base)
4. Coordination detector metrics, dense groups, peeling indicators
5. Trust internals: `T_cur`, `T_mem`, robust `z`, variance, stability, reliability, `T_min` exclusion
6. Exclusion and weight-cap columns (`n_effective`, excluded-clients-per-round)
7. `M7 vs M8` GNN comparison
8. Shifted-test family (480 runs, seeds 105–109)
9. Reproducibility 220/220 (valid evidence, but about P5)
10. P6 ledger over P5 runs (valid as a ledger demonstration; the runs it chains are superseded)
11. The 2,570-row run index and its facets
12. `/api/evaluation/findings`

## 4. P17-reconstructable elements

**Directly available [D]** — the value is in the stored artifacts, no computation beyond reading:
accuracy, precision, recall, F1, confusion counts (per configuration, per scope, four methods);
four-method comparison; scenario breakdown (6 attacked); attacker fraction at 0.20/0.30/0.40;
K = 5/10/15/20; IID vs non-IID; GNN client-level metrics; `P_k` per client per round (Proposed);
voltage `T` per client per round; `S_k` and `α_k` per client per round (Proposed); the dynamic graph's
selected edges, weights and degrees per round; 30-round validation trends for all three federated
methods and 60 epochs for centralized; attacker ids; the test-set digest; degeneracy flags.

**Derivable without rerunning [d]** — already computed in `analysis.json` / `evidence_audit.json`:
paired differences with effect sizes at configuration and cell level; the two-step ablation; honest
vs attacker distributions of T/P/S/α with Cohen's d; `P(malicious)` ROC AUC; graph degree and
isolation statistics; the three aggregate blocks (all / primary / degenerate stress); a 312-run index.

## 5. Elements that cannot be reconstructed without new experiments

| Element | Marking | Why |
|---|---|---|
| Blockchain ledger over the final experiment | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT / DATA GENERATION** | All 312 runs record `ledger: null`; no chain was built |
| Per-round aggregation weights for `fedavg` and `fedavg_trust` | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | Only `weights_last_round` is stored for those two methods |
| Full K×K similarity matrix / eligible-but-unselected pairs | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | `graph_rounds` stores only the selected sub-graph |
| Attacker fraction 0.10 | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | Not a dimension of the frozen matrix |
| `clean` (no-attack) scenario | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | Not a cell of the frozen matrix |
| Shifted / distribution-shift test | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | No shifted family in P17 |
| Reproducibility study over P17 | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | Would require re-executing runs, which Step 9's instruction and the "do not rerun" rule forbid |
| Component-level ablation of the detection bundle | **NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT** | Step 11's finding: the four components move together |

None of these is a defect. Each is a boundary of what the frozen experiment was designed to produce.

---

## 6. Recommended dashboard strategy

| Option | Effect | Risk for the demonstration |
|---|---|---|
| **A** — keep the old page, label it superseded | Cheapest; nothing breaks | **Leaves no dashboard view of the frozen final experiment at all.** When the examiner says "show me your results", you point at a page you are disclaiming. Weak |
| **B** — rebuild the Research Evaluation page in place from P17 | One authoritative page | Destroys a working, verified Phase-14/15 artifact. `audit_p8.py` W2 asserts `src/eval/pages` is exactly `["Performance.jsx"]`; `test_p7`, `test_p9`, `test_p14`, `test_p15` and `smoke-demo.mjs` assert the current contract. It also makes the P5 evidence — reproducibility 220/220, the LOO family, the sensitivity sweep, the 49 P6 ledger artifacts — unreachable, discarding visible evidence of the project's development |
| **C** — new "Final Research Evaluation" surface, historical page retained and labelled | Final results get their own page with P17 provenance; the historical page remains, clearly marked | Two pages to explain. Mitigated by a banner |

### Recommendation: **C, with A's labelling folded in** [REC]

1. Add a **new, separate** surface (`final.html` → `src/final/`) that reads P17 artifacts only.
2. Add a **banner** to the existing `eval` page: "Earlier architecture (P5/M8). The final
   experiment's results are on the Final Research Evaluation page." Text only — W2 checks the page
   *list* and the metric-versus-confusion arithmetic, so a banner does not break it.
3. Keep the `/stored` research views reachable and label them the same way.
4. Keep the P6 ledger view, and use the **live demo** ledger for the final-architecture tamper proof.

Why C is safest for a final-year demonstration:

- **A new directory breaks no existing contract.** Because W2 pins `src/eval/pages` to exactly one
  file, a new page *inside* `src/eval/` is the one change guaranteed to fail the audit. A sibling app
  avoids that entirely, so the 711-test suite, the 63 compliance checks and the frozen manifest all
  stay green while the new page is built.
- **The historical page becomes an asset instead of a liability.** Two architectures, honestly
  labelled, evidence the development path — and the examiner question "what did you change and why?"
  then has a screen to point at. Deleting it invites "so where is the work you described?"
- **It keeps the evidence that P17 cannot supply**: the ledger at scale, reproducibility, and the
  leave-one-out family, each reachable and each labelled as the earlier architecture.
- **The numbers barely differ, so nothing is hidden by keeping both.** With ≤ 0.4 pp between the two,
  the only thing the old page could mislead about is *provenance* — which a banner fixes directly.
- **It fails safe.** If the new page is unfinished on demonstration day, the old one still works and
  the frozen artifacts still speak for themselves. Option B has no fallback.

---

## 7. Exact files that would change — **only if** a rebuild is later authorised

Nothing below has been done. This is the change list, not a change.

### New files (no existing artifact touched)

| File | Purpose |
|---|---|
| `scripts/aggregate_p17_evaluation.py` | Read `results/p17/matrix/` + `analysis.json`; write `results/p17/dashboard/evaluation.json`. A **new** directory — `results/p14`, `results/p5`, `results/p6` and `results/p17/matrix` stay untouched |
| `dashboard/final.html` | Third HTML entry |
| `dashboard/src/final/entry.jsx`, `App.jsx` | New app root |
| `dashboard/src/final/pages/Performance.jsx` | Accuracy / precision / recall / F1 / confusion, four methods |
| `dashboard/src/final/pages/Comparison.jsx` | Paired differences and the two-step ablation |
| `dashboard/src/final/pages/Robustness.jsx` | Attacker fraction, K, IID vs non-IID, scenario |
| `dashboard/src/final/pages/ClientLevel.jsx` | GNN client-level, kept separate from record level |
| `dashboard/src/final/pages/Mechanism.jsx` | T / P / S / α distributions, graph degree, validation trends |
| `dashboard/src/final/pages/Stress.jsx` | The 36 attacker-majority configurations, labelled |
| `tests/test_p18_final_dashboard.py` | Contract tests for the new surface: metrics equal their own confusion arithmetic; client level never merged with record level; the degenerate 36 never enter a primary figure; no value hard-coded |

### Existing files that would need edits

| File | Edit | Blast radius |
|---|---|---|
| `src/fdia/api/app.py` | Add `GET /api/evaluation/final` (additive route) and register the new served root | `tests/test_p7.py` asserts the route inventory → will need the new route added |
| `dashboard/vite.config.js` | Add the `final` input entry | `tests/test_p15.py` package manifest changes |
| `dashboard/index.html` | Add the launcher card | `smoke-demo.mjs` may assert the launcher's links |
| `dashboard/src/eval/pages/Performance.jsx` | **Banner text only** — no metric, no source change | Safe against W2 (which checks the page list and the arithmetic), but `test_p14`/`test_p7` should be re-read before editing |
| `dashboard/scripts/smoke-demo.mjs` | Add browser checks for the new pages (the existing 65 stay) | Its own count assertion |
| `scripts/audit_p8.py` | Add a new check (e.g. W4) for the final surface. **Do not alter W2** | Compliance count 63 → 64 |
| `scripts/package_p8.py` | Ship the new dashboard bundle and `results/p17/dashboard/` | `tests/test_p15.py` manifest and SHA-256 |
| `package.json` / `npm run audit:hardcoded` | Extend the decimal-literal scan to `src/final/` | None |

### Explicitly not to be touched

`results/p14/*` · `results/p5/*` · `results/p6/*` · `results/p17/matrix/*` ·
`src/fdia/pipeline/p17_matrix.py` · `src/fdia/pipeline/p17_eval4.py` · any trust, similarity, graph,
GNN or aggregation module · the frozen manifest · W2.

### Estimated effort

One aggregation script, one API route, six pages, one test module, and seven small edits to existing
files. No experiment, no model, no artifact regeneration. The frozen manifest should still verify
18,945/18,945 at the end, because every new output lands outside it.

---

**Nothing has been changed. Awaiting your decision on A, B or C before any file is touched.**
