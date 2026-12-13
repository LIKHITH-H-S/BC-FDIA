# System overview

Blockchain-enabled trust-aware federated learning for **FDIA detection under controlled/simulated attack
scenarios on the supplied smart-grid dataset**. Every number in this document comes from a stored artifact
under `results/`; nothing here is hand-transcribed from a run that is not in the repository.

## 1. What the system is

Nine simulated smart-grid clients (K = 5, 10 or 20) train a shared false-data-injection classifier by
federated averaging. Some clients are compromised and submit poisoned updates. A trust layer scores each
update, a coordination detector looks for colluding groups, a graph neural network classifies clients from
their trust history, and the aggregation rule down-weights or excludes what it does not trust. Every round is
then written to an append-only hash-linked ledger so the decisions can be audited after the fact.

The entire pipeline is a **simulation on one supplied dataset**. It is not a deployment, not a live grid
connection, and not a real distributed blockchain. `docs/LIMITATIONS.md` is the honest boundary of what the
results support.

## 2. The eight methods

Each method adds exactly one mechanism to the one before it, so any difference in the results is attributable.

| Method | Aggregation weight | What it adds |
|---|---|---|
| M1 | `n_k` | plain FedAvg baseline, no defence |
| M2 | `T · n_k` | inverse-distance trust `T = 1/(1+d)`, `d = ‖Δ_k − median Δ‖` |
| M3 | rule A | robust z-score trust `T = 1/(1+max(0,z))`, `z = (d−med)/(1.4826·MAD+1e-8)` |
| M4 | rule A | trust memory `T_mem = 0.7·prev + 0.3·cur` |
| M5 | rule C | trust variance, stability `1−4·Var`, reliability `(a+1)/(n+2)`, calibrated exclusion |
| M6 | rule C | coordination detector on top of M5 (`excluded = M5 OR coordinated`) |
| M7 | rule C | GNN client classifier without coordination features |
| M8 | rule C | GNN client classifier with coordination features |

Rule C is `a_k = 1[k ∈ S] · min(n_k, 2·median n) · T_mem · (1 − p_k)`, normalised. If `Σ a_k ≤ 1e-12` the round
falls back and keeps the previous global model rather than aggregating nothing.

Thresholds (`T_min`, `T_susp`, `τ_var`, `θ_ρ`, `p_thr`) are calibrated on **honest-only runs, seeds 200–219**,
with no attacker labels and no test data. `results/calibration/` holds every calibration artifact and the
provenance fields that prove this.

## 3. Pipeline, phase by phase

```
P0  data preparation      1,000 unique rows, fixed 700/150/150 split, frozen nominal feature ranges
P1  federated core        deterministic CPU FedAvg, per-round records
P2  trust layer           M2-M5, honest-only calibration
P3  coordination          cosine graph, densest-subgraph peeling, four conditions + deviation gate
P4  GNN                   2-layer edge-weighted GCN, 12 node features, threshold at FPR <= 0.05
P5  integrated matrix     2,570 runs: paired M1-M8 over scenarios, K, IID/non-IID, plus five sub-studies
P6  ledger                hash-linked blocks, Merkle roots, proof-of-work, structured verification
P7  dashboards            read-only API + two React dashboards over the stored artifacts
P8  validation            compliance audit, frozen manifest, reproducibility, packaging
P9  demonstration UI      interactive demo/inference path over the same validated pipeline
P11 demo UI cleanup       inference-only primary dashboard: measurements in, the system's decisions out
P12 demo semantics        230 V measurement baseline; demonstration graph edges at a fixed 0.80 similarity
P13 demo UI               input-only Client Input; research columns and the tamper control removed
P14 two purposes          primary result = voltage assessment only; research evaluation = standard metrics
P15 one proposed model    the user-facing evaluation reports the combined proposed model's performance only
```

## 3a. Two ways in

**Demonstration (P9).** The main dashboard's seven sections — Overview, Client input, Federated training,
Trust & GNN, Aggregation, Blockchain, Final result — let an examiner enter smart-grid measurements for a few
clients and watch the pipeline process them. `Voltage (V)` is the primary field, with its frozen nominal
range (210–250 V) shown from `config/nominal_ranges.yaml`; all 15 model features are enterable.

A demonstration run reaches the trust layer the way a real measurement would: the entered value becomes that
client's own training data, so its model update changes and the trust layer sees the deviation. Each entered voltage is also assessed against a **230 V nominal reference** in bands at 85/90/110/115% of it
— a reading-level assessment that is never a feature, a trust input or an input to the graph, the GNN, the
decision or the weights. On the demonstration path graph edges are created where the cosine similarity of two
clients' model updates is strictly greater than 0.80; the research path keeps the calibrated
`median + kappa·MAD` rule.

The primary demonstration is an **inference demonstration**: the examiner supplies measurements, and the
system decides for itself whether each client is trusted, suspicious or malicious. There is no attacker
selection and no ground truth on that path, so what the pages show is the detector's own conclusion. Such a
run uses the reserved `live` seed role, is held in memory, is **never written under `results/`**, and never
enters the P5 index or any evaluation figure.

**Research evaluation.** The evaluation dashboard (`eval.html`, 10 pages) and the per-run technical views
("Stored run detail", 9 pages) are unchanged and read only the stored P5/P6 artifacts.

## 4. Attack scenarios

Primitives are scaling `U(2,4)`, additive `N(0.25r, 0.10r)` and stealthy `clip(x+δ)`, `δ ~ U(±0.15r)`, applied
as replacement poisoning with label concealment. Wrappers add on-off and coordinated behaviour.

| Scenario | What it is |
|---|---|
| `clean` | no attacker |
| `A_single` | one attacker |
| `B_independent` | several independent attackers |
| `C_coordinated` | four attackers sharing one perturbation draw plus 0.01 jitter |
| `C_sub` | three of the four collude |
| `D_on_off` | attacker active intermittently |
| `E_stealthy` | small bounded perturbation |
| `F_majority` | attacker fraction 0.6 |

A separate **shifted** test overlay (scaling 1.5–2.0, additive μ=0.15, stealthy η=0.10) probes generalisation
to attack strengths the GNN never saw.

## 4a. Two purposes, two results

**Primary demonstration.** The user-facing result is the **voltage assessment** alone: the entered reading
against the 230 V nominal reference, in bands at 85/90/110/115% of it. It is a pure function of the reading
(`fdia/demo/measurement.py`), takes no model input, and cannot be overridden by trust or the detection model
— nor can it influence them. The federated training, trust scoring, client graph, detection and aggregation
all still run over the configured rounds and are recorded in the ledger; their figures are simply not the
headline the primary interface reports.

**Research evaluation.** One page: the **Combined Proposed Model** — trust scoring, coordination detection,
GNN client classification and trust-aware aggregation — with its accuracy, precision, recall, F1 and
confusion matrix at both evaluation levels, and nothing after it. The figures are pooled by
`scripts/aggregate_eval_metrics.py` into `results/p14/evaluation_metrics.json` and served at
`/api/evaluation/metrics`: record level over 355 runs of that model, every per-run confusion reconstruction
validated against the run's own stored accuracy; client level sums the counts exactly as stored.

The per-method progression M1 → M8 is no longer part of the user-facing evaluation. The implementations, the
stored per-method analysis (`results/p5/analysis/`) and every evaluation endpoint remain for reproducibility,
and the headline per-method figures below are unchanged.

## 5. Headline results

2,570 runs: 1,280 main, 480 shifted, 240 scale, 190 majority, 310 leave-one-out, 70 sensitivity.
Paired over 160 (cell, partition, seed) triples; Wilcoxon signed-rank, two-sided.

**Trust helps the global model.** M5 over the FedAvg baseline: record F1 +0.0164 (p = 1.3e-06), attack success
rate −0.0633 (p = 5.8e-08), attacker weight share −0.1052 (p = 1.4e-24). M8 over M1: record F1 +0.0200,
ASR −0.0837, attacker weight share −0.1433, all p < 1e-04.

**The GNN finds more attackers, at a cost in false positives.** Paired client F1: M7−M5 = +0.097
(p = 2.2e-10), M8−M6 = +0.109 (p = 1.7e-11). Honest false-positive rate rises with it: +0.026 and +0.029
(both p < 1e-22). On clean runs the honest FPR is 6.8% (M7) and 8.7% (M8), above the 5% target the validation
threshold was chosen for. At node level over 48,000 client-rounds, M8 reaches ROC-AUC 0.808, F1 0.517,
recall 0.394 at FPR 0.040.

**Coordination features add nothing measurable.** M8 is not significantly better than M7 on any metric
(every p ≥ 0.196; client F1 +0.0115, p = 0.632). The ablation agrees: removing the coordination features
changes client F1 by −0.010.

**The coordination detector never fires.** Across all 2,570 runs it flagged zero groups, so M6 is identical to
M5 in all 160 paired cells (every paired difference exactly 0.0, Wilcoxon undefined). The colluders in
Scenario C never satisfy the `coord_1` degree condition. This is reported as a method limitation and the
thresholds were **not** retuned to make it fire.

**Memory alone is not an improvement.** M4−M3 record F1 is −0.0059 (p = 1.7e-04); the gain appears only once
variance, stability and reliability arrive in M5 (M5−M4 record F1 +0.0041, client F1 +0.112).

## 6. Auditability

Each round becomes one block: `index`, `timestamp_logical`, `previous_hash`, `records`, `merkle_root`,
`aggregate_hash`, `config_hash`, `nonce`, `difficulty`, `block_hash`. Serialization is canonical (sorted keys,
list order preserved, int and float distinct, −0.0 normalised, NaN rejected), Merkle leaves are domain-separated
(`0x00` leaf, `0x01` node), and proof-of-work requires three leading hex zeros at the smallest nonce. Verification
returns a structured status: `valid`, `invalid_block`, `invalid_merkle`, `invalid_aggregate`,
`invalid_records_digest`, `broken_chain`, `invalid_config_hash` or `invalid_pow`. A tamper demonstration edits
block 12 and shows which status it produces.

The ledger is an **audit layer, not a detector**. It records decisions; it never influences them.

## 7. Reproducibility

Determinism comes from a fixed seed tree: `SeedSequence([seed, label])` with reserved labels per stream, CPU
only, one thread, `torch.use_deterministic_algorithms`. A run's identity is its `config_hash`, and the run id
carries the first eight hex characters of it.

Evidence, with its provenance kept distinct:

* **From P5** — 220 sampled runs covering every run set, method and scenario were re-executed from scratch and
  matched byte-for-byte. This is sampled evidence, not a reproduction of all 2,570 runs.
* **From P8** — `results/p8/reproducibility.json`: canonical ordering deterministic and content-defined across
  all 2,570 stored runs (395 cells, zero cells with more than one order, zero alphabetical orders);
  config hashes re-derived and still matching for one run of each of the six sets; the demonstration ledger
  rebuilt in memory and byte-identical to the stored copy, which was not touched; a short run repeated in
  memory giving an identical final model hash. P8 did **not** rerun the matrix.
* **Frozen baseline** — `results/p8/frozen_manifest.json` records a SHA-256 for all 18,945 files (1,265 MB) of
  the P0–P7 artifact tree; `scripts/verify_frozen.py` re-checks them.

## 8. Where things are

```
src/fdia/            data, fl, trust, coordination, gnn, decision, eval, ledger, api, pipeline
src/fdia/pipeline/p9_demo.py   the demonstration/inference path (in memory, writes nothing)
src/fdia/api/demo.py           its endpoints, under /api/demo
config/              base configuration and ledger settings
scripts/             run_p4, run_p5, analyze_p5, run_p6, run_api, audit_p8, freeze_manifest,
                     verify_frozen, repro_p8, package_p8
tests/               test_p0 .. test_p8
dashboard/           Vite project, two entries: main dashboard (7 demonstration sections plus 9
                     stored-run views), research evaluation (model performance)
results/p5/index/    one JSONL line per run - the quickest way to see what was executed
results/p5/analysis/ method summary, paired comparisons, GNN and coordination metrics, sensitivity
results/p6/          ledgers for twelve demonstration runs
results/p8/          compliance audit, frozen manifest, reproducibility verification, packaging report
docs/LIMITATIONS.md  what these results do and do not support
docs/DEMO.md         a 10-15 minute walkthrough
README.md            the phase-by-phase development log
```
