# Blockchain-Enabled Trust-Aware Federated Learning for FDIA Detection

**Evaluation wording (binding):** *FDIA detection under controlled/simulated attack scenarios on the supplied
smart-grid dataset.* The source dataset contains no FDIA labels; every FDIA label here is created by controlled
injection. `Fault Type` and `Failure Risk` are metadata only.

**Status:** all phases P0–P9 are implemented. Eight methods (M1 FedAvg → M8 trust + coordination + GNN),
2,570 evaluation runs, a simulated hash-linked audit ledger, an interactive demonstration UI over the same
validated pipeline, the read-only research dashboards, and a validated submission package.

### Start here

| Document | What it is for |
|---|---|
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | the system, the eight methods, the headline results and where everything lives — **read this first** |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | what these results do and do not support, including two honest negative results |
| [`docs/DEMO.md`](docs/DEMO.md) | the 10–15 minute faculty demonstration, then the research walkthrough |
| `results/p8/P8_COMPLIANCE.md` | 63 architecture-compliance checks, each with its evidence |
| `results/p5/analysis/summary.json` | every reported figure, as stored |

Three results an examiner should know before reading further: trust significantly reduces attacker influence
(M8 over FedAvg: attacker weight share −0.14, attack success rate −0.08, p < 1e-06); the GNN raises paired
client F1 by +0.11 but costs honest false positives (6.8–8.7% on clean runs, above the 5% target); and the
coordination detector **flagged zero groups across all 2,570 runs**, so M6 equals M5 everywhere and M8 is not
statistically better than M7 on any metric. Those negative results are reported as findings, not tuned away —
see `docs/LIMITATIONS.md` §4–§5.

### Run it

```bash
pip install -r requirements.txt -r requirements-api.txt
cd dashboard && npm install && npm run build && cd ..
PYTHONPATH=src python scripts/run_api.py --serve-dashboards     # http://127.0.0.1:8000/main.html
```

The main dashboard opens on the demonstration flow: enter the participating clients and their measurements,
and each stage shows what the pipeline produced. **Research evaluation →** opens the stored-experiment
dashboards, which are unchanged. A demonstration run is held in memory and is never stored as a research
result.

Everything below this line is the **phase-by-phase development log**, kept in the order the work was done. It
records what each phase implemented and what was still missing at the time, so the status notes inside a phase
section describe that phase, not the finished system.

---

> **Status at the end of P3:** P0 (data, split, attacks, ground truth), P1 (clean federated-learning core, M1),
> P2 (server-side trust layer, M2–M5) and P3 (coordinated-attack detection, M6) are implemented. **Trust and
> coordination are observers: decisions are computed and logged, and the global model is still aggregated with
> plain FedAvg.** The GNN, malicious probability p_k, trust-aware aggregation (rule C), the blockchain ledger,
> the API and the dashboards are not yet implemented at this point. The complete proposed method (M8) is not
> implemented at this point.

Phase P0 builds the foundation only: dataset loading and deduplication, the fixed split, frozen nominal scaling,
configuration, seed streams, client partitioning, the FDIA attack generator and ground truth. **No model is
trained and no metric is produced in P0.**

## Install

```bash
python -m pip install -r requirements.txt     # Python 3.10+
```

## Run P0

```bash
export PYTHONPATH=src
python -m fdia prepare -v                         # dedupe, split, ranges, eval sets
python -m fdia build-scenarios --seed 100         # all presets (A-F, C-sub, clean), IID + non-IID
python -m fdia build-run --scenario C_coordinated --seed 100          # one run
python -m fdia build-run --scenario E_stealthy --seed 101 --set fl.num_clients=20 --set partition.mode=non_iid
python -m fdia build-run --scenario C_coordinated --seed 105 --overlay config/scenarios/shifted.yaml
python -m pytest -q                               # P0 validation tests
# or everything at once:
scripts/run_p0.sh
```

`--set key=value` overrides any config field (dotted path). A seed must lie in its role's range
(`seeds.roles`); e.g. test runs use 100–104, shifted tests 105–109, calibration 200–219 (honest only).

## Layout

```text
config/default.yaml           all parameters (Pydantic-validated)
config/nominal_ranges.yaml    frozen feature ranges (derived once from the training split)
config/scenarios/*.yaml       scenario presets A-F, C_sub, clean, shifted overlay
data/raw/                     ExpandedDataSet_1.xlsx (unchanged)
src/fdia/config.py            schema + validation + overlay loading + config hash
src/fdia/seeding.py           independent seed streams
src/fdia/data/                loader (dedupe), split, preprocess (ranges, scaling), partition
src/fdia/attacks/             primitives, injector, plan (who/when/params), client_data, eval_sets, ground_truth
src/fdia/io/writer.py         deterministic JSON/CSV output
src/fdia/pipeline/p0.py       prepare() and build_run()
src/fdia/cli.py               command line
tests/                        P0 validation tests
```

## Generated files

```text
results/prepared/dataset_meta.json        row counts, duplicates removed, feature/metadata columns
results/prepared/unique_rows.csv          1,000 unique rows (base_row_index, source_row, features, metadata)
results/splits/split.json                 700/150/150 indices, data_seed, digest
results/eval_sets/{val,test}_manifest.json      counts, provenance rules, metric scopes
results/eval_sets/{val,test}_records.csv  150 originals + 450 derived attacked copies each, provenance columns
results/eval_sets/{val,test}_ground_truth.json   exact per-record parameters (vectors included)
results/runs/<run_id>/meta.json           seeds, config hash, digests, versions; metrics: null
results/runs/<run_id>/config.resolved.yaml
results/runs/<run_id>/partition.json      client -> base_row_index, Fault Type mix
results/runs/<run_id>/attack_config.json  attack settings (no identities)
results/runs/<run_id>/ground_truth.json   per client, per round/client, per eval record
```

`run_id = <scenario>_K<k>_<partition>_s<seed>_<config-hash[:8]>`. The hash covers every setting except the
output directory.

## Ground-truth isolation

`ground_truth.json` and `fdia.attacks.plan` are written/owned by the attack module. Clients hand the FL side only
`ClientRoundData(client_id, round, X, y, n_samples)`. From P1 onward, trust, coordination, GNN and aggregation code
must not import `fdia.attacks.ground_truth`/`plan` or read `ground_truth.json`; only evaluation may.

## Implementation notes — choices not fixed by the specification [REC]

1. **Nominal ranges:** min/max of the training split, rounded outward to one decimal step below each range's
   order of magnitude (e.g. Voltage 210–250 V, Frequency 49.5–50.5 Hz). Frozen in `config/nominal_ranges.yaml`
   with the split digest; re-derived only with `prepare --rederive-ranges`.
2. **Seed streams:** `data_seed` drives split and eval sets only. `run_seed` drives five independent streams
   (partition, examples, attack, train, gnn) via `SeedSequence([seed, stream_label])`; each can be overridden.
3. **Attacker selection:** a permutation of clients from the attack stream; the first *n* are attackers. For one
   seed, attacker sets are nested across fractions (0.1 ⊂ 0.2 ⊂ …), which keeps fraction sweeps paired.
4. **Attacker count:** explicit ids > `num_attackers` > fraction × K rounded half-up (minimum 1 if fraction > 0).
5. **Parameter granularity:** scaling factor *s* drawn once per attacker per run (D2 used one per client);
   additive ε drawn per poisoned record per round; stealthy poisoning uses one δ vector per attacker
   (`poison_delta: per_attacker`, shared within a coordinated group). Labelled examples and eval sets draw all
   parameters per record.
6. **Coordinated groups:** one parameter draw per group; jitter N(0, jitter × range) per member per round, only for
   coordinated members.
7. **Poisoning — [CHANGE] replacement semantics (`attack.poison_assembly: replace`, main experiments):** while
   active, an attacker overwrites round(β × n_base) of its own base records with falsified versions labelled 0
   (β = proportion of base records poisoned). Its training-sample count n_k is unchanged, so honest and malicious
   clients under the same partition have comparable n_k. `poison_assembly: append` (falsified copies added, n_k
   grows) is kept only as an explicitly named sensitivity mode and is not used by any preset. `falsify_all` alters
   every local record in place and keeps labels. The approved aggregation cap min(n_k, 2 × median n) is unchanged
   (`fl.n_samples_cap_factor`, applied from P1).
8. **Labelled examples at honest clients:** ρ × n_base injected copies, label 1, fixed for the run (not
   re-drawn each round), primitive chosen uniformly.
9. **Held-out evaluation provenance:** the split keeps 150 original validation and 150 original test records.
   Each evaluation set lists every original once (`origin: original`, y = 0, `is_independent_sample: true`) plus
   one derived attacked copy per primitive (`origin: derived_attack`, y = 1, `is_independent_sample: false`) that
   points to its original via `original_record_id` and `base_row_index`. 600 evaluation records = 150 independent
   originals + 450 derived copies. Neither originals nor derived copies ever enter client training, and dataset-size
   claims count originals only. Every metric must name its scope: `original`, `derived_attack`, `full` or
   `balanced` (150 originals + 50 derived copies per primitive). See `results/eval_sets/<split>_manifest.json`.
10. **Attack features:** `continuous` = the 14 non-binary features; Grid Interconnection Status is never altered.

11. **Group-size rule [GUIDE rule, base REC]:** minimum coordinated group size = max(2, ⌈log₂ K⌉): K = 5 → 3,
    K = 10 → 4, K = 20 → 5 (integer arithmetic, no floating-point rounding). Ground truth records each group's size,
    the minimum and `condition: coordinated | small_group`. Scenario C keeps a group of 4 at every K; at K = 20 it is
    intentionally below the minimum and belongs to the small-group (C-sub) condition. No override exists.


---

# Phase P1 — clean federated-learning core (method M1)

## Architecture

```text
config ──► P0 artefacts (fixed 700/150/150 split, partition, ClientRoundData per round, eval sets)
             │
ExperimentRunner ── builds Clients (id + data provider + LocalTrainer) and a FederatedServer
             │
FederatedServer.run_round(r):  broadcast copy of GlobalModel ─► each Client trains E epochs on its
             ClientDataset ─► ClientUpdate(n_k, w_k, Δw_k, losses) ─► FedAvgAggregator ─► new GlobalModel
             │
record-level evaluation (validation/test, every scope) ─► results/p1/<run_id>/
```

| Module | Role |
| --- | --- |
| `fl/model.py` | `FDIAMLP`, `build_model` (isolated init RNG), `GlobalModel` (hands out copies), hashing |
| `fl/client.py` | `ClientDataset` (= P0 `ClientRoundData`), `LocalTrainer`, `Client`, `ClientUpdate` |
| `fl/aggregation.py` | `FedAvgAggregator` with shape/name/finite checks and a missing-client policy |
| `fl/server.py` | `FederatedServer`, `RoundState` |
| `fl/runner.py` | `ExperimentRunner`: wiring, round loop, persistence |
| `eval/metrics.py`, `eval/record_level.py` | confusion-matrix metrics (undefined → null), scoped evaluation |

## Model and training

- 15 → Linear 32 → ReLU → Linear 16 → ReLU → Linear 1 → sigmoid; 1,057 parameters.
- Adam, learning rate 0.005, batch size 16, 2 local epochs, binary cross-entropy (computed as
  `BCEWithLogitsLoss`, the numerically stable form of sigmoid + BCE).
- Each client trains a deep copy of the broadcast global model; the server model is never touched by clients.
- The trainer receives only `ClientRoundData(client_id, round, X, y, n_samples)`; it cannot tell clean from
  poisoned records, and no ground truth reaches it or the aggregator.

## FedAvg (M1)

```text
w_global(t+1) = Σ_k ( n_k / Σ_j n_j ) · w_k(t+1)
```

n_k is the client's actual training-sample count (original records + labelled FDIA examples; unchanged under
attack in replacement mode). Accumulation is float64 in sorted client order, so the result does not depend on
arrival order. Incompatible states (names, shapes, non-finite values, n_k ≤ 0, duplicates, unknown clients) are
rejected. `missing_client_policy: error` (default) refuses to aggregate if a client is missing;
`renormalize` averages over participants only and records the missing ids. M1 uses raw n_k; the 2 × median cap
belongs to aggregation rule C (P5).

## Seed roles

| Stream | Drives |
| --- | --- |
| `split` (from `data_seed`) | 700/150/150 split, evaluation sets |
| `partition` | client partition |
| `examples` | labelled FDIA examples at clients |
| `attack` | attacker choice, attack parameters, poisoning |
| `init` | global model initialisation |
| `train` | local batch order (per client, round, epoch) |
| `eval` | reserved; P1 evaluation draws no random numbers |
| `gnn` | reserved for P4 |

Each stream can be overridden in `seeds.overrides`. Runs are CPU-only with
`torch.use_deterministic_algorithms(True)` and one thread; GPU execution is not supported because it cannot
guarantee bit-identical results.

## Partitioning

IID: 700 original training records split evenly — 140 (K = 5), 70 (K = 10), 35 (K = 20) per client; each
client also holds ρ = 0.5 × that many labelled FDIA examples derived from its own records, so n_k = 210, 105, 53.
Non-IID: Dirichlet(β = 0.5) over the `Fault Type` metadata column (approved specification), reproducible from
the partition seed. **Note:** the P1 brief mentions partitioning by "binary target labels". The original records
have no FDIA label before injection (all are clean, y = 0), so a label-based Dirichlet split is not defined here.
The approved `Fault Type` partition is kept; a label-skew variant would need the share of labelled examples per
client to vary instead.

## Result schema (`results/p1/<run_id>/`)

```text
meta.json                 method M1, seeds, config hash, architecture, parameter layout, components (all detection
                          components false), final global model SHA-256, library versions
config.resolved.yaml      full configuration
split_manifest.json       split digest and sizes, frozen-range hash, evaluation-set files and hashes
client_partitions.json    per client: original records, labelled examples, n_k, base_row_index
round_history.json        per round: global hashes before/after, global update norm, global training loss,
                          validation/test loss and accuracy (balanced scope), and per client: n_k, FedAvg weight,
                          local loss before/after, local epochs, update norm, model norm, parameter count,
                          update file + SHA-256
timings.json              wall-clock round and client training seconds (kept apart: not reproducible)
models/global_round_000.pt ... global_round_030.pt     {"state_dict", "round", "run_id"}
updates/round_001/c00.pt ...                             {"delta": Δw_k (1,057 float32), "n_samples", ...}
metrics/validation.json, metrics/test.json               clean_classifier_metrics for scopes
                          original | derived_attack | full | balanced, plus detection rate per primitive
ground_truth.json         evaluation only
```

`run_id = M1_<scenario>_K<k>_<partition>_s<seed>_<config-hash[:8]>`; the hash covers model, optimiser,
learning rate, batch size, epochs, K, partition and β, rounds, aggregation and seeds, but not the output directory.

**Metric naming.** P1 metrics are `clean_classifier_metrics`: record-level quality of a model trained with no
malicious clients. They are not FDIA attack-detection metrics under adversarial clients, and no attack success
rate is computed. Every number names its scope.

## Commands

```bash
export PYTHONPATH=src
python -m fdia train --scenario clean --seed 100                       # K=10 IID, 30 rounds
python -m fdia train --scenario clean --seed 100 --set partition.mode=non_iid
python -m fdia train --scenario clean --seed 100 --set fl.num_clients=20
python scripts/verify_p1.py      # four clean runs + byte-level reproducibility check
python -m pytest -q
```

## Known limitations (P1)

- Stealthy within-range injections are almost undetectable at record level (about 3–6% detection on the derived
  stealthy copies) because the 15 features are independent and near-uniform; this was expected (assumption D2)
  and is why client-level detection is part of the design.
- Accuracy is reported on the balanced scope (150 originals + 150 derived copies); originals alone contain no
  positives, so recall/precision/F1/MCC are null on the `original` scope by definition.
- Results are from single seeds; multi-seed statistics start with the experiment matrix.
- CPU-only determinism; no GPU path.

## Next phase

See Phase P2 below.


---

# Phase P2 — server-side trust layer (M2–M5, logged only)

**Aggregation in P2 is still FedAvg (M1).** The trust layer is a read-only observer of the round loop: it receives
the client ids and the update vectors Δw_k the server received, computes trust for every requested method, and logs
decisions. A test proves the final global model of a trust run is bit-identical to the same run without trust.
**Coordination detection, the GNN, the blockchain ledger and trust-aware aggregation are not implemented.**

## Methods

All methods use only Δw_k (never self-reported loss/accuracy, labels or attacker identities).

| Method | Definition | Exclusion (logged) |
| --- | --- | --- |
| M2 median-distance trust [DOC: R §3.4] | d_k = ‖Δ_k − median(Δ)‖₂ (element-wise median; equal to ‖w_k − w_med‖), T_k = 1/(1 + d_k) | never |
| M3 dynamic trust | T_cur = 1/(1 + max(0, z_k)) with the robust z below; recomputed each round, no memory | T_cur < T_min |
| M4 trust memory [GUIDE] | T_mem(t) = α·T_mem(t−1) + (1−α)·T_cur(t), α = 0.7; first observation initialises (T_mem = T_cur) | T_mem < T_min |
| M5 variance/stability [GUIDE] | M4 + Var_k = (1/R) Σ (T_cur,r − mean)² over **all completed rounds** (main), stability = 1 − 4·Var (clamped to [0, 1]) | T_mem < T_min, or Var > τ_var once ≥ r_min = 3 rounds are completed |

**Robust normalisation** (`trust/robust.py`): reference = element-wise median of the K updates; distance = Euclidean;
med = median of the K distances; MAD = median |d − med|; z = (d − med)/(1.4826·MAD + 1e-8). With MAD = 0 the
denominator is ε, so clients at the median distance get z = 0 and any client above it gets a very large z; if all
distances are equal every z is 0. No mean/std normalisation is used.

**Reliability** (logged for M3–M5, used in no P2 decision): (a + 1)/(n + 2) with n = rounds observed before the
current one and a = those not excluded by this method's trust rules. Never uses GNN output, coordination, ground
truth or the current round's decision.

**Suspicious** flag (logged): not excluded, and trust below T_susp or (M5) variance above τ_var_susp.

`trust.variance_window` accepts an integer as a sensitivity option; the main configuration is `all`.

## T_min calibration (honest only)

`fdia calibrate` runs the clean engine (role = calibration, seeds 200–219 by default, no attackers, test set never
scored) for one (K, partition) and pools every client's trust from round 3 onward:
M3 → T_cur, M4/M5 → T_mem, M5 → Var (rounds ≥ r_min). It selects T_min = 1st percentile, T_susp = 5th percentile,
τ_var = 99th percentile, τ_var_susp = 95th percentile (numpy linear quantiles; levels in `calibration.quantiles`),
and stores candidate values at `calibration.candidate_quantiles` together with the distribution summary.
The file records `uses_attacker_labels: false`, `uses_test_data: false`, and a signature (K, partition, β, α,
MAD scale, ε, variance window, r_min); a trust run refuses a calibration file whose signature does not match.

```bash
python -m fdia calibrate                                   # full: 20 seeds x 30 rounds -> results/calibration/K10_iid.json
python -m fdia calibrate --tag smoke --set "calibration.seeds=[200,201,202,203]"
```

## Trust run mode and smoke scenarios

```bash
python -m fdia trust-run --scenario clean --seed 100 --set trust.calibration_file=results/calibration/K10_iid_smoke.json
python -m fdia trust-run --scenario C_coordinated --seed 100 --set trust.calibration_file=...
python scripts/verify_p2.py     # smoke calibration + clean and A-F trust runs + reproducibility
```

Scenarios: `clean`, `A_single`, `B_independent`, `C_coordinated`, `D_on_off`, `E_stealthy`, `F_majority`
(P0 generator, replacement poisoning, unchanged).

## Output schema (`results/p2/<run_id>/`)

Everything a P1 run writes, plus:

```text
trust/M2.json ... trust/M5.json   {run_id, method, phase, aggregation note, parameters, thresholds, calibration file
                                   + SHA-256, rounds: [{run_id, method, round, clients: [...]}]}
                 client record:   client_id, deviation, z, T (M2), T_cur, T_mem, previous_T_mem, alpha,
                                   trust_variance, stability, variance_threshold, variance_excluded, reliability,
                                   eligible_rounds, non_excluded_rounds, excluded, exclusion_reason, suspicious
                                   (null where a field does not apply to the method)
trust_eval.json                   evaluation only, computed after the run from ground truth: per method mean trust
                                   honest vs malicious, ROC-AUC of (1 − trust) vs identity and vs active rounds,
                                   exclusion confusion matrices, honest false-exclusion rate (client-round level)
```

`TrustHistory.by_client()` gives the per-client view of a method's rounds.

## Separation guarantees (tested)

- `fdia.trust` imports nothing from attacks, ground truth, evaluation, data split, GNN, coordination or ledger code;
  its only inputs are (round, client ids, update vectors).
- Logged trust is recomputed exactly from the persisted `updates/*.pt` files alone.
- Trust values depend on update values, not client identities (permutation test).
- Calibration refuses attacked configurations; calibration, GNN and validation roles never score the test set.

## Notes

- Adding the `trust` and `calibration` sections changed the config hash, so P1 run ids differ from those in the P1
  report (hash suffix only); P1 behaviour and results are unchanged.
- In P2 a `trust_eval` "exclusion" is a logged decision; FedAvg still used every client, so attack effects on the
  global model are not yet reduced.

## Next phase

See Phase P3 below.


---

# Phase P3 — coordinated-attack detection (M6, logged only)

Pipeline per round: Δ_k → M5 trust (P2, unchanged) → similarity graph → dense-subgraph peeling → four conditions →
deviation gate → M6 decision → **ordinary FedAvg**. The coordination observer runs after the trust observer and only
reads its M5 records; nothing flows back into trust (tested: trust files are identical with and without P3), and
the global model is bit-identical to plain FedAvg (tested). No GNN, p_k, rule C or ledger.

## Algorithm (`src/fdia/coordination/`)

| Step | Definition | Source |
| --- | --- | --- |
| Similarity | s_ij = cos(Δ_i, Δ_j), clipped to [−1, 1]; a zero-norm update has similarity 0 to everyone | [REC] |
| Threshold | θ_sim = median(s_ij, i<j) + κ · MAD(s_ij, i<j) with the **raw** MAD (no 1.4826 factor), κ = 3 (sensitivity 2.5/3.0/3.5); self-similarities excluded; zero MAD → θ_sim = median; not clipped (θ > 1 → no edges) | [CHANGE] approved P3 correction |
| Graph | undirected edge when s_ij ≥ θ_sim, weight s_ij; no self-loops (`self_loops: false` recorded for the GNN) | approved spec |
| coord_1 group membership (client) | 1 + deg(i) ≥ m, m = max(2, ⌈log₂ K⌉): K=5→3, 10→4, 20→5 | [GUIDE] rule, base [REC] |
| Candidates + coord_2 dense connectivity (group) | connected components of qualifying nodes; peel the member with the smallest (ρ_i, weighted within-group degree, index) until ρ(C) = 2|E(C)|/(|C|(|C|−1)) ≥ θ_ρ or \|C\| < m; peeled remainders are re-split and processed; groups are disjoint | [GUIDE] range 0.70–0.85, procedure [REC] |
| coord_3 temporal persistence (group) | P(C) = (1/W) Σ_{last W rounds} 1[ρ_t(C) ≥ θ_ρ] for the exact same member set, W = 3; holds when P(C) ≥ π; incomplete window counts as 0; no future rounds | [GUIDE] W, [REC] formula |
| coord_4 synchronized trust (group) | in every window round t: std(z_C^t) ≤ 5th percentile of std(z) over 200 random subsets of size \|C\| (Generator(SeedSequence([coordination_seed, t, \|C\|])), without replacement, ddof = 0); \|C\| < 2 → false | [REC] |
| Gate (group) | D = ‖mean_C Δ − median_{non-members} Δ‖; z_D robust vs non-members' distances to that median (1.4826·MAD + 1e-8); passes when z_D ≥ 3 and \|C\| ≤ ⌊0.5 K⌋ | [REC] |
| Decision | coordinated = coord_1 ∧ coord_2 ∧ coord_3 ∧ coord_4 ∧ gate; groups meeting 2–3 conditions are `suspicious_group`; M6 exclusion = M5 exclusion ∨ coordinated (logged only) | approved spec |

Reliability for M6 is the M5 value: coordination does not feed back into any trust quantity (P3 brief §12).

## Calibration

- θ_ρ (honest only): clean runs on calibration seeds; per round, peeling at each candidate in {0.70, 0.75, 0.80,
  0.85}; false-group rate = share of rounds with ≥ 1 dense group; select the smallest candidate with rate ≤ 1%,
  else 0.85.
- π (validation only), judged on **candidate dense group-rounds** (rounds ≥ W), never on trust exclusions:
  (a) real attacked validation runs (seeds 30–39, scenarios A–E), candidates labelled by Jaccard ≥ 0.5 with a true
  group; (b) the synthetic persistence suite `fdia.validation.synthetic_persistence` (seeded by the validation seeds;
  a persistent or 2-of-3 intermittent coordinated group plus a one- or two-round accidental group) run through the
  real detector. Source = (a) if it has any true candidate group-round, else (b). Criterion: max candidate-group F1
  subject to false-coordination rate ≤ 1%, ties → larger π; a full tie is recorded and π = 1.0 is kept. The file also
  records, for each π, how many true candidate group-rounds fail persistence, synchronized trust and the gate.
- Output `results/calibration/coordination_K<k>_<partition>[_tag].json`; `coordination.density_threshold` /
  `persistence_pi` in config override the file and are recorded.

```bash
python -m fdia calibrate --tag smoke --set "calibration.seeds=[200,201,202,203]"
python -m fdia calibrate-coordination --tag smoke --set trust.calibration_file=results/calibration/K10_iid_smoke.json \
    --set "calibration.seeds=[200,201,202,203]" --set "coordination.validation_seeds=[30,31]"
python -m fdia m6-run --scenario C_coordinated --seed 100 --set trust.calibration_file=results/calibration/K10_iid_smoke.json \
    --set coordination.calibration_file=results/calibration/coordination_K10_iid_smoke.json
python scripts/verify_p3.py
```

## Outputs (`results/p3/<run_id>/`)

P2 outputs plus `coordination/M6.json` (per round: threshold, κ, m, θ_ρ, W, π, edge count, graph density, candidate
components, groups with density, group_mean_z, member_z_std, sync threshold, persistence, coord_1–4, gate, status,
and `client_indicators` per client: coord_1–coord_4, gate, coordinated, group_id, m5_excluded, excluded,
exclusion_reason; plus the peel log), `coordination/graphs/round_NNN.json` (similarity matrix, threshold, median,
MAD, edges with weights, degree, graph density) and `coordination_eval.json` (evaluation only).

## Findings from the smoke runs (reported, not fixed) — after the raw-MAD correction

- Scenario C: θ_sim per round ≈ 0.35–0.94; 29 edge-rounds summed over 30 rounds (at most 4 edges in any one round),
  of which 23 edge-rounds join two colluders (at most 4 of the 6 possible colluder pairs in a single round, round 20),
  so the similarity signal points at the right clients, but it is too sparse: in no round are all four colluders mutually connected
  enough for coord_1 (1 + degree ≥ 4), so no candidate group forms and nothing is flagged. Classified as a
  method/attack-signal limitation, not an implementation issue (on synthetic updates with a clear shared direction the
  same code flags the group, see tests).
- π: on real validation runs only 1 candidate group-round existed (not a true group). On the synthetic suite π = 2/3
  and π = 1 give identical decisions: the synchronized-trust condition, which must hold in every round of the W = 3
  window, already blocks every true candidate that persistence 1.0 would block (and more). The tie is recorded and
  π = 1.0 is retained.

## P4 — GNN client-level malicious classification (M7, M8)

P4 adds an offline-trained, 2-layer edge-weighted GCN (PyG `GCNConv` 12→32→2, ReLU, dropout 0.3, self-loops,
`p_k = softmax(Z)[k,1]`). The GNN runs **after trust (M5) and coordination (M6) and before aggregation** through the
server's pre-aggregation hook. In P4 its predictions are **logged only**: FedAvg, trust and coordination are unchanged
(a test checks that the global model hash equals the P3 run).

* Graph: the P3 graph for the same round (cos ≥ median + 3·raw MAD, weights = cos, self-loops added by GCNConv).
* Features (12): T_cur, T_mem, z, similarity, trust_variance, stability, reliability, update_norm_ratio,
  coord_1..coord_4. M7 zeroes coord_1..4 in training and inference; M8 uses the P3 indicators.
* Seeds: train 0–29 (role gnn_train), validation 30–39, test 100–104, shifted test 105–109. Calibration seeds
  200–219 (tag `p4`, K=10, iid and non_iid).
* Training data: P3/M6 simulations with the GNN disabled; scenarios A, B, C, C_sub, D, E; fractions 0.1–0.4 for
  B/D/E; partitions alternate by seed for train/validation (both partitions on test). Labels = client identity;
  the active-round flag is metadata. Labels are attached from the attack plan after each run.
* Scaler fitted on training graphs only (`FeatureScaler.fit` refuses other splits). Adam lr 0.01, wd 5e-4,
  ≤300 epochs, batch 32 graphs, class-weighted CE, early stopping on validation loss (patience 20).
* `p_thr` = max validation F1 subject to validation FPR ≤ 0.05; `p_susp` = 0.3.

Run: `PYTHONPATH=src python scripts/run_p4.py --stage all` then `python scripts/verify_p4.py`.
Outputs: `results/p4/gnn/{M7,M8}/` (model.pt, scaler.json, config.json, training_curve.json,
validation_metrics.json, threshold.json), `results/p4/runs/<run_id>/` (gnn_predictions.json, gnn_metrics.json,
graph_features.json), `results/p4/test_summary.json`, `results/p4/verify_p4.json`.

**Finding.** P3 coordination indicators fire on <1% of nodes, so they carry almost no signal. On the held-out test
seeds, M8 and M7 differ by ≈0.004 ROC-AUC. Zeroing the coordination columns of the trained M8 changes p on 495 of
45,000 nodes (ΔROC-AUC 0.0013). The coordination features did **not** contribute materially. Scenario C remains the
weakest case (ROC-AUC ≈0.70–0.71, test FPR 0.06–0.07 above the 0.05 validation target).
P4 results are component validation, not final M1–M8 experiment results.

## P5 — Integrated pipeline and paired M1–M8 evaluation

Round order (server): local training → collect updates → canonical order → [server reference] → trust (M2–M5)
→ coordination (P3) → GNN features + inference (P4) → **decision** (exclusions, weights) → aggregation → next
global model. Each update is scored before it can influence the aggregate of its own round
(`test_update_is_scored_before_it_contributes` fails for a server that aggregates first).

* Methods (`src/fdia/decision/methods.py`): M1 FedAvg; M2 rule A `T·n_k` with raw `1/(1+d)`, no exclusion;
  M3–M8 rule C `1[k∈S]·min(n_k, 2·median n)·trust·(1−p_k)`, fallback to W(r−1) when Σa_k ≤ 1e-12.
  Exclusion triggers: M3 `T_cur<T_min`, M4 `T_mem<T_min`, M5 + variance, M6 + coordinated flag, M7 M5 + `p_k≥p_thr`
  (G7), M8 M6 + `p_k≥p_thr` (G8). Leave-one-out variants: `M8-no_memory|no_variance|no_coordination|no_gnn|no_coord_features`.
* Canonical client order: fixed at round 1 by the SHA-256 of each round-1 update, so renaming or reordering
  clients changes no output (trust, coordination, GNN, weights, model; tests replay recorded updates).
* Server-reference mode (`trust.reference: server`, majority stress only): the server trains one update per round
  on 50 validation records (25 clean, 25 injected) and uses it instead of the median reference.
* Per-run outputs: `results/p5/runs/<set>/<run_id>/{meta.json, rounds.json (ledger-ready per-round records),
  metrics.json, ground_truth.json}`; flat index `results/p5/index/<set>.jsonl`.

Reproduce:
```
PYTHONPATH=src python scripts/run_p5.py --stage all        # calibrations + 6 run sets (resumable)
python scripts/analyze_p5.py && python scripts/repro_p5.py && python scripts/report_p5.py
```
Results: `results/p5/P5_RESULTS.md`, `results/p5/analysis/*.csv|json`.

P5 notes: (1) every P5 run uses one canonical data preparation built from the default attack parameters
(`canonical_prepared`), so all scenarios and methods share the same evaluation records; the shifted overlay changes
client attacks only. This was found by the reproducibility audit (the first shifted runs had built their evaluation
copies from the shifted parameters) and fixed before the reported shifted results were produced.
(2) The package ships per-run folders for seed 100 of the main set only; every other run folder is regenerated by
`scripts/run_p5.py` (the index and analysis files contain the metrics of all 2,570 runs).

### P5 isolation of the server-reference experiment (verified, no code change)

The trusted server-reference model (spec Area 5 option B, audit row 21) is a **majority-attack reference
experiment only**. `trust.reference` defaults to `median`, no scenario overlay changes it, and only the
`majority` run set requests `server` — for scenario F at K = 5 and K = 10, methods M2–M8. All 1,280 main runs,
480 shifted, 240 scale, 310 leave-one-out and 70 sensitivity runs recorded `reference: median` and carry no
`server_reference_records` key, so the `ServerReference` hook was never constructed and no validation record was
read for them. With the median reference `RoundState.reference_delta` stays `None` for every round, so trust,
coordination (including its deviation gate) and the GNN features all take the element-wise median of the received
updates, exactly as in P2–P4. The two configurations also cannot be mixed by accident: `trust_signature` carries
`reference`/`server_records` only in server mode, so `load_thresholds` refuses a server calibration file in a
median run and vice versa, the `config_hash` and `run_id` differ, and the server runs are stored under
`results/p5/runs/majority/` with `reference` in `meta.json` and in the flat index.

One artifact is shared, in one direction only: the coordination thresholds θ_ρ = 0.70 and π = 1.0 were selected
under the median reference (`coordination_signature` deliberately excludes `reference`, since they describe the
client-client similarity graph) and the F server-reference runs reuse them as explicit overrides. No main M1–M8
run reads anything derived from the server reference.

### P5 canonical client order (verified, no code change)

`CanonicalOrder` is hook 0 of every P5 run — before the server reference, trust, coordination, the GNN, the
decision and aggregation. It reads only `st.updates` (`client_id`, `delta`) and fixes the order at round 1 as
`sorted(clients, key=(sha256(round-1 delta), client_id))`, then keeps it for the whole run. It therefore cannot
depend on the method id, ground-truth labels, trust scores, coordination decisions, GNN probabilities or
aggregation results: an AST check confirms the module touches only those two update attributes, and across the
2,570 stored runs every experiment cell has exactly one canonical order shared by all eight methods and by both
reference modes, and none of the 2,570 orders equals the alphabetical one.

## P6 — Simulated hash-linked blockchain ledger and auditability

P6 adds an **audit layer around** the approved pipeline, not another detector. It reads the per-round records P5
already wrote (`results/p5/runs/<set>/<run_id>/rounds.json` and `meta.json`), serializes them canonically, hashes
them, links each block to the previous one, and verifies the result. It never influences trust, coordination, GNN
inference, the decision or aggregation, never modifies a client update, and never introduces ground truth into
inference: `src/fdia/ledger/` imports nothing from those packages, no pipeline module imports it, and a test
asserts `fdia.ledger` is not even loaded when a P5 run executes.

**What the ledger provides:** tamper evidence, traceability, integrity verification, configuration binding and
round-level auditability.

**What it does NOT provide:** decentralized consensus, production blockchain security, Byzantine fault tolerance,
cryptographic identity management, or protection against a malicious operator who controls the whole storage and
execution environment. It is a **simulated hash-linked blockchain ledger** throughout: one FL round is one block,
one trusted writer, no network.

* **Block fields** (approved schema): `index`, `timestamp_logical`, `previous_hash`, `records`, `merkle_root`,
  `aggregate_hash`, `config_hash`, `nonce`, `difficulty`, `block_hash`, plus `records_digest`, `run_id`, `method`,
  `round`, `schema` and the round's non-client fields. `timestamp_logical` is `"<run_id>#r<round:03d>"` — logical,
  never wall-clock.
* **Canonical serialization** (`ledger/canonical.py`): UTF-8, `ensure_ascii`, no whitespace, sorted mapping keys,
  list order preserved (client order is audited content), ints and floats kept distinct, shortest round-trip float
  repr, `-0.0` normalised, NaN/Inf rejected.
* **Merkle** (`ledger/merkle.py`): domain-separated leaves (`0x00`) and nodes (`0x01`), left-to-right pairing, an
  odd node promoted unchanged (never duplicated), a single leaf is the root, and a fixed sentinel for no records.
* **`aggregate_hash`** covers round, both global-model hashes, the fallback and all-excluded flags, the client
  order, the eligible/excluded sets, the similarity threshold and every `(client_id, a_k, weight)` triple.
* **`block_hash`** = SHA-256 of the canonical payload listed in `ledger/block.py`, which excludes `block_hash`
  itself and binds the records through `records_digest` and `merkle_root`.
* **Simulated proof of work**: `block_hash` must start with `difficulty` hex zeros (3, from `config/ledger.yaml`);
  the nonce is the smallest value from 0 upward that satisfies it, so mining is deterministic. Ledger settings live
  in their own file, deliberately outside the P5 `Config`, because adding a field there would change every
  `config_hash` and invalidate the stored P5 run ids.
* **Verification** (`verify_chain`) returns a structured result with per-block checks and the status codes
  `valid`, `invalid_block`, `invalid_merkle`, `invalid_aggregate`, `invalid_records_digest`, `broken_chain`,
  `invalid_config_hash`, `invalid_pow`, plus `first_invalid_block` and the chain links.
* **Tamper demo** (`ledger/tamper.py`): on a deep copy, one client's `T_mem` in block 12 is raised to 0.95
  (approved demonstration). Three variants show the three distinct failures — record edit only
  (`invalid_merkle` + `invalid_records_digest`), digests repaired but not re-mined (`invalid_block`), and fully
  re-mined (`broken_chain` at the next block, with every later block needing re-mining).

Reproduce:
```
PYTHONPATH=src python scripts/run_p6.py          # 12 ledgers: M1-M8 on C_coordinated K10 IID s100,
                                                 # plus M8 on clean, D_on_off and F_majority (both references)
```
Artifacts: `results/p6/<set>/<run_id>/ledger/{ledger,ledger_summary,verification,tamper_demo}.json` and
`results/p6/index.json`. The `<set>/` level mirrors the P5 hierarchy and is required, because a run id is derived
from the configuration and five configurations appear in two run sets. No P5 result file is read for writing or
modified by P6.

## P7 — Dashboards (read-only API + two React applications)

P7 adds a presentation layer. It introduces no ML logic and changes no experiment definition: both dashboards
read generated artifacts through a read-only adapter, and every number they display arrives from that API.

### Architecture

```
results/p5/{index,runs,analysis}/…  ─┐
results/p6/{index.json,<set>/<run_id>/ledger/…} ─┤
results/calibration/*.json          ─┘
                │  read-only, no write endpoint
                ▼
   src/fdia/api  (FastAPI adapter: store.py, app.py, whatif.py)
                │  /api/…   JSON + CSV exports
       ┌────────┴─────────┐
       ▼                  ▼
 dashboard/main.html   dashboard/eval.html
 Main system dashboard  Evaluation dashboard
 (operational demo)     (research comparison)
```

Two separate applications in one Vite project: each has its own HTML entry, its own bundle and its own
navigation, and they share only the presentation library in `dashboard/src/lib/`.

### Start

```
# 1. API (read-only; serves results/ only)
PYTHONPATH=src python scripts/run_api.py                       # http://127.0.0.1:8000, docs at /docs

# 2a. dashboards in development (Vite proxies /api to the API above)
cd dashboard && npm install && npm run dev                     # http://localhost:5173/
#      launcher http://localhost:5173/           main http://localhost:5173/main.html
#                                                evaluation http://localhost:5173/eval.html

# 2b. or build once and let the API serve them from one origin
cd dashboard && npm run build
PYTHONPATH=src python scripts/run_api.py --serve-dashboards     # http://127.0.0.1:8000/
```

`cd dashboard && npm run audit:hardcoded` runs the static check that no experimental value is written into the
dashboard source (the same rule is enforced from `tests/test_p7.py`, so it also runs in the Python suite).

### Routes

Main system dashboard (`/main.html#/…`): Overview, FL workflow, Rounds, Clients/trust, Similarity/coordination,
GNN detection, Decision/aggregation, Blockchain ledger, What-if.
Evaluation dashboard (`/eval.html#/…`): M1–M8 comparison, Research findings, Scenario analysis, IID vs non-IID,
K = 5/10/20, Shifted test, Ablation/leave-one-out, Sensitivity, GNN ROC/PR, Exports.

API: `/api/health`, `/api/runs`, `/api/runs/facets`, `/api/runs/{set}/{run_id}` plus `/rounds`, `/rounds/{r}`,
`/clients`, `/clients/{id}`, `/trust`, `/coordination`, `/gnn`, `/aggregation`, `/ground_truth`, `/ledger`,
`/ledger/verification`, `/ledger/tamper`; `/api/ledgers`; `/api/evaluation/{summary,methods,scenarios,partitions,
scale,shifted,ablation,sensitivity,gnn,coordination,paired,findings}`; `/api/evaluation/export/{name}.csv`;
`/api/calibration`; and the single `POST /api/whatif`. Full schema at `/docs`.

### Operational dashboard vs evaluation dashboard

The **main dashboard** demonstrates the system working on **one selected run**: it shows that run's stages,
per-round records, decisions, weights and ledger blocks. Every page carries the run identity (run id, config
hash, method, scenario, K, partition, seed, round), so it is always clear which experiment produced a value.
The **evaluation dashboard** answers research questions **across the matrix** and never shows a single run's
internals; its numbers come from the aggregated analysis tables with 95% confidence intervals over 5 paired seeds.

### Real results vs what-if simulation

Everything on both dashboards is a stored experiment result except the **What-if** page, which is visually
separated (striped border) and labelled **“Simulation / What-if — not an experimental result”**. It recomputes
aggregation weights for hypothetical inputs through `POST /api/whatif`, which persists nothing: a test hashes the
whole artifact tree before and after a what-if call and asserts it is unchanged. A missing value is shown as
**“Not available for this experiment”** and is never replaced by zero, a previous value or an average.

### Simulated blockchain vs production blockchain

The Blockchain page uses the P6 artifacts and calls the ledger a **tamper-evident simulated hash-linked
blockchain ledger**. The “Verify Ledger” button returns the P6 verifier's own structured result
(`fdia.ledger.chain.verify_chain` via `verification.json`) — the frontend contains no verification logic — and the
tamper demonstration replays the stored `tamper_demo.json`. The page lists what the ledger does not provide:
decentralized consensus, production blockchain security, Byzantine fault tolerance, cryptographic identity
management, and protection against an operator who controls the whole storage and execution environment.

### Data handling

The API is read-only: no write endpoint exists, the only POST computes and returns. A `(set, run_id)` pair is
served only if it appears in the P5 index, identifiers are pattern-checked and resolved paths must stay inside
`results/`, absolute filesystem paths are stripped from every response, and no raw model parameter is exposed —
only the SHA-256 digests the artifacts already contain. The run index is paginated (50 by default, 500 maximum),
so the 2,570-run matrix is never shipped to the browser at once.
