# Demonstration walkthrough (10–15 minutes)

Two walkthroughs. **Part A is the faculty demonstration** added in P9: an examiner enters client measurements
and watches the pipeline process them. **Part B** is the research walkthrough over the stored experiments,
for questions about the evaluation. Neither needs the internet, and no screenshots are included in this
repository: run the steps and the real pages appear.

---

# Part A — the faculty demonstration (10–15 minutes)

```bash
pip install -r requirements.txt -r requirements-api.txt
cd dashboard && npm install && npm run build && cd ..
PYTHONPATH=src python scripts/run_api.py --serve-dashboards       # http://127.0.0.1:8000/main.html
```

One command serves the API and the built dashboards together, so there is nothing to coordinate on the day.
(During development, `npm run dev` on port 5173 proxies `/api` to the API instead.)

### 1. Overview (1 min)
Open `http://127.0.0.1:8000/main.html`. The page states what the system does in one sentence and shows the
eleven pipeline stages from **Smart grid client input** through to **Final result**. Stages tick off as the
demonstration proceeds. Say plainly: measurements in, trust and GNN detection, reduced influence for
suspicious clients, everything recorded in a tamper-evident ledger.

### 2. Client input (3 min) — the interactive part
Pick **5** clients. The page shows the **normal operating range for `Voltage (V)`: 210–250 V**, labelled as
the project's frozen configured range (derived once from the training split at data seed 0), not a result.

The page collects measurements and nothing else — no classification appears while you type. A good spread:

| Client | Voltage |
|---|---|
| C1 | 170 |
| C2 | 200 |
| C3 | 230 |
| C4 | 258 |
| C5 | 290 |

All 15 model features are enterable behind the toggle; a blank field keeps that client's own dataset
measurements. Press **Run trust analysis & federated training** — the assessment happens only once the flow
has run.

For reference while you narrate (the bands live in the backend, not on screen): readings are assessed
against a 230 V nominal reference, Trusted from 207 to 253 V, Suspicious from 195.5 to 207 V and above 253 to
264.5 V, Malicious below 195.5 V or above 264.5 V.

### 3. Federated training (2 min)
The page moves to the round-by-round view: **Round 1 / 30** advancing to 30, with the per-round sequence
(local training → model update → trust → similarity → GNN → decision → aggregation → global model). Thirty
rounds at five clients take a few seconds. Select any round to see what the server decided in it.

### 4. Trust & GNN (3 min) — the detection evidence
The table shows each client's voltage, its **measurement assessment**, its **trust** score, the **GNN
malicious probability** and whether its update was **Eligible** or **Excluded** from aggregation. The
internal trust-memory, stability and reliability figures are not shown here; they remain in the research
evaluation.

The graph is built from the clients' model updates: an edge appears wherever the cosine similarity of two
clients' updates is **strictly greater than 0.80**. Worth separating out loud: 0.80 is the *edge-creation*
threshold for the graph, while the GNN's own malicious-probability threshold is a different number entirely
(shown under **Technical details**). A sparse or empty graph is a measured outcome — real update vectors
rarely reach 0.80 similarity — not a broken page; the edge count is displayed.

Two sections:
* **Trust scores** per client — current trust, trust memory, stability, reliability, with an **Entered**
  column showing what was typed. Make the distinction out loud: *Entered* is a measurement, everything else
  is calculated from the client's update behaviour. C3 sits far below the others.
* **GNN detection** — the client graph drawn from this run's own similarity matrix (nodes coloured by
  decision, edges where similarity passed the round's threshold), the plain-language explanation, and a
  **Technical details** toggle for the variant, thresholds and model digest. Below it, trust against GNN
  malicious probability and the decision. Click C3's row to see the decision path:
  trust + GNN probability → decision → aggregation weight.

### 5. Aggregation (2 min) — the project's contribution
The weight table (records, trust, GNN probability, raw weight `a_k`, final aggregation weight) and a bar
showing each client's share of the global model update. The line to say: **suspicious client updates receive
reduced influence, and an excluded one contributes nothing at all.** Note that exclusion lasts one round — a
client is never banned and regains weight if its trust recovers.

### 6. Blockchain (2 min)
The latest blocks with index, logical timestamp, previous hash, Merkle root, aggregate hash, block hash and
verification status, and **✓ Blockchain integrity verified**. State clearly that this is a **simulated
hash-linked ledger**, not a production or decentralized blockchain: it gives tamper *evidence* — an
alteration is detectable.

The tamper demonstration is no longer a control on this page. The stored demonstrations for the twelve
research ledgers remain in `results/p6/<set>/<run_id>/ledger/tamper_demo.json`, and Part B step 3 walks
through one if an examiner asks.

### 7. Final result (1 min)
Participating clients, training rounds, trusted versus suspicious counts, and ledger integrity. Then the
decision table — client, voltage, trust, GNN malicious probability, decision, aggregation weight — which
answers the one question the demonstration exists to answer: *after running the pipeline, what did the system
decide for each client?*

Say the honest thing while it is on screen: these are the detector's own conclusions, and a client marked
*suspicious* is being watched while still contributing. One run over five clients illustrates the mechanism;
the paired M1–M8 comparison under **Research evaluation** is the evidence about how well it works.

### If asked about the research behind it
**Research evaluation →** in the sidebar opens the evaluation dashboard: M1–M8, scenarios, scale,
partitions, the shifted test, ablation and sensitivity. **Stored run detail** holds the per-run technical
views of the stored experiments. Part B below is the walkthrough for those.

### What to be straight about
A demonstration run is **not** a stored research result: it runs with a reserved live-demo seed, is held in
memory, is never written under `results/`, and never enters the P5 index or any evaluation figure. Every
page labels it. The entered-value override is a demonstration input path, not one of the approved attack
primitives, and the pages say so.

### Optional: verify the demonstration UI before the viva
```bash
PYTHONPATH=src python scripts/run_api.py --serve-dashboards &
cd dashboard && npm run smoke:demo        # needs Chrome; set CHROME_PATH if it is not on the usual path
```
41 checks drive the whole flow in a real browser and assert each stage rendered real data.

---

# Part B — the research walkthrough

Everything shown below reads stored artifacts.

**Reference run used throughout:** `M8_C_coordinated_K10_iid_s100_144d10fe` — method M8, scenario
`C_coordinated` (four colluding attackers), K = 10, IID, seed 100, 30 rounds. Its M1–M8 siblings on the same
cell are also present, so any method can be compared against it.

## 0. Setup (≈2 min, once)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # core + P4 GNN
pip install -r requirements-api.txt                      # API and dashboard backend
```

Python 3.11+ and CPU only; no GPU is used anywhere. If PyTorch Geometric is awkward to install, every step
below except re-running a P4/P5 experiment still works, because the dashboards and ledger read stored files.

Confirm the tree is intact before demonstrating anything:

```bash
PYTHONPATH=src python scripts/verify_frozen.py
```

Expect `"verdict": "OK"` with every phase reporting 0 changed.

## 1. What was actually run (≈1 min)

```bash
wc -l results/p5/index/*.jsonl                 # 2,570 runs across six sets
head -1 results/p5/index/main.jsonl | python -m json.tool | head -30
```

Each line is one run: its `run_id`, `config_hash`, method, scenario, K, partition, seed and headline metrics.
The run id ends in the first eight characters of the config hash, so identity is content-derived.

## 2. The dashboards (≈5 min — the centre of the demo)

Two terminals.

```bash
# terminal 1 - read-only API
PYTHONPATH=src python scripts/run_api.py                 # http://127.0.0.1:8000

# terminal 2 - dashboards
cd dashboard && npm install && npm run dev
```

Open the **main dashboard** (`/main.html`) and keep the reference run selected in the run picker at the top;
the run id and config hash stay visible on every page.

| Page | What to point out |
|---|---|
| Overview | the run's configuration and headline metrics, read from `results/p5/runs/...` |
| Workflow | the per-round sequence: trust → coordination → GNN → decision → aggregation |
| Trust | `T_cur`, `T_mem`, `z`, variance, stability, reliability per client per round; attackers separate from honest clients only after the calibrated threshold is applied |
| Coordination | the similarity graph and the four conditions. **It flags nothing** — that is the real result (`docs/LIMITATIONS.md` §4), not a broken page |
| Gnn | per-client `p_malicious` against the P4 threshold 0.7391, and the M8-vs-M7 comparison read live from the analysis artifacts |
| Decision | the Rule C weights, who was excluded, and any ε-fallback round |
| Rounds | the round record that the ledger block is built from |
| Blockchain | block hashes, Merkle roots, nonces and the structured verification status — all stored values; the page computes no hash itself |
| WhatIf | override a `p_malicious` and see the weights recomputed. Clearly labelled hypothetical; stored artifacts are never written |

Then open the **evaluation dashboard** (`/eval.html`), which is matrix-wide rather than per-run:

Methods → Scenarios → Partitions → Scale → Shifted → GnnCurves → Ablation → Sensitivity → Findings →
Exports. The two pages worth dwelling on are **Findings**, where every statement is generated from
`results/p5/analysis` at request time rather than transcribed, and **Ablation**, which shows coordination
contributing nothing.

A null metric anywhere renders as "Not available for this experiment" — never as zero.

## 3. The ledger and tamper evidence (≈3 min)

```bash
python -m json.tool results/p6/index.json | head -20
python -m json.tool results/p6/main/M8_C_coordinated_K10_iid_s100_144d10fe/ledger/verification.json
python -m json.tool results/p6/main/M8_C_coordinated_K10_iid_s100_144d10fe/ledger/tamper_demo.json
```

Twelve ledgers, 30 blocks each, all `valid`, all config hashes re-derived, all tamper demonstrations detected.
The tamper demo edits block 12 and shows which structured status that produces — the point being that an
alteration is *detectable*, not prevented. Say plainly that this is a simulated single-process ledger, not a
distributed blockchain (`docs/LIMITATIONS.md` §9).

Rebuild it and compare, without touching the stored copy:

```bash
PYTHONPATH=src python scripts/repro_p8.py
```

`ledger_rebuild` reports every file byte-identical and `stored_ledger_untouched: true`.

## 4. Validation evidence (≈2 min)

```bash
PYTHONPATH=src python scripts/audit_p8.py        # 63 architecture-compliance checks
python -m pytest -q                              # full suite
```

`results/p8/P8_COMPLIANCE.md` is the readable version: each check names the requirement, the verdict and the
evidence it was decided on. `results/p8/reproducibility.json` carries the determinism evidence, and it keeps
the provenance distinct — the 220 byte-identical sampled runs are **existing P5 evidence**, not a rerun of the
matrix.

## 5. If you want to see a run execute (optional, ≈1 min)

```bash
PYTHONPATH=src python scripts/run_p5.py --set main --method M8 --scenario C_coordinated \
    --K 10 --partition iid --seed 900 --rounds 6 --out results/scratch
```

Seed 900 is in the reserved "live demo" range (900–999), so it cannot collide with any reported run. Nothing
under `results/p5` or `results/p6` is written.

## Talking points, in order

1. Eight methods, each adding one mechanism, so every difference is attributable.
2. Trust significantly reduces attacker influence: attacker weight share −0.14 and ASR −0.08 for M8 over
   FedAvg, p < 1e-06.
3. The GNN finds more attackers (+0.11 paired client F1) but costs false positives (6.8–8.7% on clean runs,
   above the 5% target).
4. Two honest negative results, neither hidden: the coordination detector never fires, and M8 is not
   significantly better than M7 on any metric.
5. Under a 60% attacker majority every trust method fails, because the median reference is itself poisoned.
6. The ledger gives tamper evidence and a complete audit trail — and it is a simulation.
7. All of it is reproducible: content-derived run ids, a frozen SHA-256 manifest over 18,945 artifacts, and a
   verifier that re-checks them.

## Known rough edges during a demo

* `npm install` on first run takes a minute or two.
* The Coordination page looking empty is the finding, not a failure.
* The clean-run client F1 of 0.0 is correct: with no attacker there is nothing to detect.
* Start the API before the dashboard, or the first page load shows its unavailable state until you reload.
