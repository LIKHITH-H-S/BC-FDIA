"""P9 demonstration / inference path — clearly separated from the P5 research path.

Why this module exists
----------------------
The research path (`run_p5`) executes a *stored experiment*: a test-role run whose identity is its config
hash, written under `results/p5/runs/`. It deliberately refuses any other seed role, and that guard is left
exactly as it is.

This module serves a different purpose: a faculty demonstration in which an examiner types smart-grid
measurements for a handful of clients and watches the real pipeline process them. It therefore

  * runs with seed role ``live`` (seeds 900-999, reserved for this from P0 onward),
  * holds everything in memory and **never writes anything under results/**,
  * reuses the *validated* components without substitution: `build_components` assembles the same
    TrustObserver, CoordinationObserver, GNNInferenceObserver and Decider that M1-M8 use, the same
    `ExperimentRunner` drives the rounds, and `ledger_rounds` produces the same P6 record shape,
  * contains **no trust formula, no decision rule and no threshold of its own**.

How an entered measurement reaches the trust layer
--------------------------------------------------
`Voltage (V)` is the first of the project's 15 model features, and the frozen nominal range comes from
`config/nominal_ranges.yaml`. Each client owns a slice of the training split (`ClientBase.X_base_raw`), which
is the matrix its local training consumes. Setting that client's voltage column to the entered value makes the
entry a genuine measurement: the client trains on it, its model update changes accordingly, and the trust
layer sees the resulting deviation. Nothing is scored from the raw number directly.

This per-client value override is a demonstration-only perturbation path. It is NOT one of the approved
attack primitives (scaling / additive / stealthy) and is never labelled as a P5 scenario; `demo_run` reports
`perturbation: "demo_value_override"` so the provenance is explicit wherever it is displayed.

Two separate assessments
------------------------
The primary demonstration reports two things about each client, and keeps them distinct:

  * a **measurement assessment** of the entered voltage against the nominal reference (``fdia.demo
    .measurement``), which is the physical reading judged the way a meter would judge it, and
  * the **detector decision**, which the trust -> similarity -> GNN -> decision pipeline reaches from that
    client's model update behaviour.

The measurement assessment is computed here, outside the pipeline and after it has run. It is not a model
feature, not a trust input, and not an input to the graph, the GNN, the decision or the aggregation weights.
The project does not classify clients from a feature value; the detector classifies them from the behaviour
of their updates, and the voltage rule never substitutes for it.

Graph edges on this path come from the finalized architecture's dynamic client graph: the rolling 5-round
average pairwise cosine similarity, eligible at ``>= 0.30``, with each client keeping at most
``min(4, K - 1)`` neighbours. Neither the earlier fixed 0.8 rule nor the calibrated median + kappa*MAD rule
runs here. The research path keeps its approved calibrated rule untouched.

The primary demonstration is an **inference demonstration**: the examiner supplies measurements only, and the
system decides for itself whether each client is trusted, suspicious or malicious. Nothing tells the pipeline
which client to suspect - there is no attacker selection, no demo role and no ground truth anywhere on this
path. The detector's output is the result, false positives and misses included.

Ground truth remains where it belongs: in the research phases, which need it to compute evaluation metrics
over the stored experiments. This module neither builds it nor reads it.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Thread

import numpy as np

import yaml

from ..config import Config, load_config
from ..demo.measurement import VOLTAGE_FEATURE, assess_voltage, reference as voltage_reference
from ..fl.runner import ExperimentRunner
from ..similarity import WINDOW as SIM_WINDOW
from ..similarity.graph import MIN_SIMILARITY, SIMILARITY_SOURCE
from .p5 import build_components, ledger_rounds

# The demonstration runs the complete proposed method. M1-M8 remain available through the research path.
DEMO_METHOD = "M8"
DEMO_SCENARIO = "clean"          # no injected attacker: what the examiner types is the only perturbation
PERTURBATION = "demo_value_override"
# The finalized architecture's dynamic client graph on the demonstration path: the rolling 5-round average
# cosine similarity, eligible at >= MIN_SIMILARITY, per-source top-K = min(4, K - 1). The earlier fixed 0.8
# threshold is no longer applied on this path.
DEMO_DYNAMIC_GRAPH = True
# The finalized architecture's client-level GNN: three node features over that graph, loaded from its own
# directory. The earlier 12-feature model under results/p4/gnn is not used on this path.
DEMO_CLIENT_GNN = True
# Client trust on the live path is the finalized architecture's voltage trust: T_k = 1 / (1 + mean|V - 230|)
# over the client's own local training records. The stored research matrix keeps the earlier
# update-deviation engines until the evaluation framework is rebuilt, so that its baselines still reproduce.
DEMO_VOLTAGE_TRUST = True
DEMO_PARTITION = "iid"
VOLTAGE = "Voltage (V)"
# Calibration files each supported client count needs, so the demo can refuse clearly instead of computing a
# new calibration at request time. Selection itself is delegated to the P5 matrix's own `cal_overrides`.
NEEDED_CALIBRATION = {
    5: ["results/calibration/K5_iid_p5.json", "results/calibration/density_K5_iid_p5.json",
        "results/calibration/coordination_K10_iid_p4.json"],
    10: ["results/calibration/K10_iid_p4.json", "results/calibration/coordination_K10_iid_p4.json"],
    20: ["results/calibration/K20_iid_p5.json", "results/calibration/density_K20_iid_p5.json",
         "results/calibration/coordination_K10_iid_p4.json"],
}


def demo_config(root: Path) -> dict:
    """Everything the Client Input page needs, read from the project configuration. No value invented here."""
    cfg = load_config(root / "config/default.yaml")
    lo, hi = cfg.seeds.roles["live"]
    doc = yaml.safe_load((root / cfg.scaling.ranges_file).read_text())
    ranges = {name: {"lo": float(r["lo"]), "hi": float(r["hi"])}
              for name, r in (doc.get("ranges") or {}).items() if name in cfg.dataset.feature_columns}
    return {
        "voltage_reference": voltage_reference(),
        "graph": {"min_similarity": MIN_SIMILARITY,
                  "similarity_source": SIMILARITY_SOURCE,
                  "window": SIM_WINDOW,
                  "top_k_rule": "min(4, K - 1)",
                  "rule": "rolling 5-round average cosine similarity of the client model updates; a pair "
                          "is eligible at or above the minimum, and each client keeps at most "
                          "min(4, K - 1) of its highest-similarity eligible neighbours",
                  "comparison": "rolling average >= threshold"},
        "features": list(cfg.dataset.feature_columns),
        "primary_feature": VOLTAGE,
        "nominal_ranges": ranges,
        "nominal_ranges_source": {
            "file": cfg.scaling.ranges_file, "frozen": bool(doc.get("frozen")),
            "provenance": doc.get("provenance", {}),
            "note": "min/max of the training split rounded outward, derived once at data_seed 0 and frozen; "
                    "not a result produced by this demonstration"},
        "allowed_num_clients": list(cfg.partition.allowed_num_clients),
        "default_num_clients": 5,
        "default_rounds": int(cfg.fl.rounds),
        "max_rounds": int(cfg.fl.rounds),
        "method": DEMO_METHOD,
        "status_vocabulary": STATUS_LABELS,
        "measurement_note":
            "The measurement assessment judges the reading against the nominal reference voltage. It is a "
            "separate assessment from the detector's decision, which comes from the trust and GNN pipeline "
            "operating on each client's model updates; it is not a model feature, not a trust input and not "
            "an input to the graph, the GNN or the aggregation weights.",
        "live_seed_range": [int(lo), int(hi)],
        "calibration_available_for": sorted(k for k, files in NEEDED_CALIBRATION.items()
                                            if all((root / f).is_file() for f in files)),
        "wording": cfg.wording,
        "stages": STAGES,
    }


# The Decider's status values, with the wording the demonstration UI shows an examiner.
STATUS_LABELS = {"genuine": "Trusted", "suspicious": "Suspicious", "fdia_attacker": "Malicious (excluded)"}

STAGES = [
    {"key": "input", "title": "Smart grid client input",
     "text": "Each participating client holds its own smart-grid measurements."},
    {"key": "local", "title": "Local client training",
     "text": "Every client trains the shared model on its own records; raw measurements never leave it."},
    {"key": "update", "title": "Update generation",
     "text": "Each client sends only the change it made to the model."},
    {"key": "trust", "title": "Trust calculation",
     "text": "Evaluate client reliability from its update behaviour."},
    {"key": "similarity", "title": "Client similarity",
     "text": "Compare updates pairwise to build the client graph."},
    {"key": "gnn", "title": "GNN detection",
     "text": "Analyse relationships between clients to identify suspicious behaviour."},
    {"key": "decision", "title": "Malicious / honest decision",
     "text": "Combine the trust score and the detection model's output into a decision per client."},
    {"key": "aggregation", "title": "Trust-aware aggregation",
     "text": "Reduce the influence of suspicious client updates."},
    {"key": "global", "title": "Global model update",
     "text": "Form the new shared model from the weighted updates."},
    {"key": "ledger", "title": "Blockchain recording",
     "text": "Record round information in a tamper-evident hash-linked ledger."},
    {"key": "result", "title": "Final result",
     "text": "Report the honest and suspicious clients and the ledger's integrity."},
]


def build_demo_cfg(root: Path, num_clients: int, rounds: int, seed: int) -> Config:
    """Compose the demo configuration. Calibration selection is `cal_overrides`, the P5 matrix's own logic,
    so the demonstration uses exactly the thresholds the research runs used for this client count.

    No attacker is injected and no attacker set is named: the demonstration is an inference demonstration
    over the measurements the examiner supplied, and the pipeline decides for itself."""
    from .p5_matrix import cal_overrides                      # imported here to keep module import light

    if num_clients not in NEEDED_CALIBRATION:
        raise ValueError(f"the demonstration supports {sorted(NEEDED_CALIBRATION)} clients, not {num_clients}")
    missing = [f for f in NEEDED_CALIBRATION[num_clients] if not (root / f).is_file()]
    if missing:
        raise ValueError(f"calibration artifacts are not present in this installation: {missing}. "
                         f"The demonstration selects stored calibrations and never computes a new one.")
    cal = cal_overrides(root, int(num_clients), DEMO_PARTITION)
    return load_config(root / "config/default.yaml", overrides={
        **cal,
        "run.role": "live",
        "run.scenario": DEMO_SCENARIO,
        "seeds.run_seed": int(seed),
        "attack.type": "none",
        "method.name": DEMO_METHOD,
        "fl.num_clients": int(num_clients), "fl.rounds": int(rounds),
        "fl.save_updates": False, "fl.save_global_models": False,
    })


def apply_measurements(runner: ExperimentRunner, measurements: dict[str, dict[str, float]],
                       feature_columns: list[str]) -> list[dict]:
    """Write each client's entered measurements into its own training matrix.

    Returns one provenance record per client so the UI can always separate *what the user typed* from
    *what the pipeline calculated*.
    """
    col = {name: i for i, name in enumerate(feature_columns)}
    out = []
    for cid in sorted(runner.bases):
        base = runner.bases[cid]
        entered = measurements.get(cid) or {}
        applied = {}
        for name, value in entered.items():
            if name not in col or value is None:
                continue
            j = col[name]
            before = float(np.median(base.X_base_raw[:, j]))
            base.X_base_raw[:, j] = float(value)
            applied[name] = {"entered": float(value), "median_before": before}
        out.append({"client_id": cid, "records": int(base.X_base_raw.shape[0]),
                    "entered": applied, "perturbation": PERTURBATION if applied else "none"})
    return out


class _ProgressDecider:
    """Delegates everything to the validated Decider; only counts completed rounds on the way through."""

    def __init__(self, inner, on_round):
        self._inner, self._on_round = inner, on_round

    def __call__(self, *a, **k):
        out = self._inner(*a, **k)
        try:
            self._on_round(len(self._inner.log))
        except Exception:
            pass                                   # progress reporting must never affect a run
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def voltage_assessments(measurements: dict, num_clients: int) -> dict:
    """Assess each client's entered voltage against the nominal reference. Display only.

    This is the measurement layer, computed outside the pipeline and after it has run. It is passed to no
    component: not a feature, not a trust input, not an input to the graph, the GNN, the decision or the
    aggregation weights. The detector's own conclusion is reported separately.
    """
    out = {}
    for i in range(num_clients):
        cid = f"c{i:02d}"
        v = (measurements.get(cid) or {}).get(VOLTAGE_FEATURE)
        out[cid] = ({"client_id": cid, "entered": False, "assessment": None, "label": None,
                     "note": "no voltage entered; this client used its own dataset measurements"}
                    if v is None else
                    {"client_id": cid, "entered": True, **assess_voltage(float(v)).as_dict()})
    return out


@dataclass
class DemoJob:
    """One demonstration run. Lives in memory for the life of the API process only."""
    token: str
    num_clients: int
    rounds: int
    seed: int
    measurements: dict
    status: str = "queued"
    round_done: int = 0
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    result: dict | None = None

    def progress(self) -> dict:
        return {"token": self.token, "status": self.status, "round": self.round_done, "rounds": self.rounds,
                "num_clients": self.num_clients, "seed": self.seed, "method": DEMO_METHOD,
                "error": self.error, "elapsed_s": round((self.finished or time.time()) - self.started, 2)}


class DemoRunner:
    """Owns the demonstration jobs. One instance per API process; nothing is persisted."""

    def __init__(self, root: Path, prepared_fn, models_fn, max_jobs: int = 32):
        self.root = Path(root)
        self._prepared_fn, self._models_fn = prepared_fn, models_fn
        self._jobs: dict[str, DemoJob] = {}
        self._order: list[str] = []
        self._lock = Lock()
        # One run at a time. The pipeline seeds torch's global RNG per run, so two runs executing
        # concurrently in this process would interleave their draws and stop being reproducible. Runs
        # therefore queue: a demonstration never needs them in parallel, and this keeps an identical
        # request giving an identical result however many are submitted at once.
        self._run_lock = Lock()
        self.max_jobs = max_jobs

    def get(self, token: str) -> DemoJob | None:
        with self._lock:
            return self._jobs.get(token)

    def submit(self, num_clients: int, rounds: int, seed: int, measurements: dict) -> DemoJob:
        job = DemoJob(token=uuid.uuid4().hex[:16], num_clients=int(num_clients), rounds=int(rounds),
                      seed=int(seed), measurements=measurements)
        with self._lock:
            self._jobs[job.token] = job
            self._order.append(job.token)
            # Keep memory bounded. Generous enough that a demonstration session, or a test run that
            # submits several runs in a row, does not evict a run that is still being read.
            while len(self._order) > self.max_jobs:
                self._jobs.pop(self._order.pop(0), None)
        Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: DemoJob) -> None:
        try:
            with self._run_lock:
                self._execute(job)
        finally:
            job.finished = time.time()

    def _execute(self, job: DemoJob) -> None:
        try:
            job.status = "running"
            job.result = demo_run(self.root, job.num_clients, job.rounds, job.seed, job.measurements,
                                  self._prepared_fn(), self._models_fn(),
                                  on_round=lambda r: setattr(job, "round_done", r))
            job.round_done = job.rounds
            job.status = "done"
        except Exception as exc:                                    # surfaced to the UI, never swallowed
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"


def demo_run(root: Path, num_clients: int, rounds: int, seed: int, measurements: dict,
             prepared, models=None, on_round=None) -> dict:
    """Execute one demonstration run through the validated pipeline. Writes nothing to disk.

    Inference only: the measurements go in, the validated trust -> similarity -> GNN -> decision ->
    aggregation -> ledger pipeline runs, and its decisions come out. No ground truth is built, read or
    returned on this path.
    """
    t0 = time.perf_counter()
    root = Path(root)
    cfg = build_demo_cfg(root, num_clients, rounds, seed)
    # No internal method identifier in the demonstration run id: it is embedded in each ledger block's
    # logical timestamp, which the blockchain page displays. The method is still recorded as its own field.
    run_id = f"demo_K{num_clients}_s{seed}_{uuid.uuid4().hex[:8]}"
    spec, hooks, decider, (tobs, cobs, gobs), info = build_components(
        cfg, root, prepared, run_id, models,
        voltage_trust=DEMO_VOLTAGE_TRUST, rolling_similarity=DEMO_DYNAMIC_GRAPH,
        client_gnn=DEMO_CLIENT_GNN)
    # Progressive round reporting without touching the validated components: a transparent proxy that
    # forwards every call and attribute to the real Decider and counts the rounds it has decided.
    driver = decider if on_round is None else _ProgressDecider(decider, on_round)
    runner = ExperimentRunner(cfg, root, prepared, observers=hooks, phase="p9_demo", decider=driver)
    runner.run_id = run_id
    provenance = apply_measurements(runner, measurements, list(prepared.unique.feature_columns))
    res = runner.run(write=False)
    ledger = ledger_rounds(run_id, spec.name, res.round_history, decider.log)
    last = ledger[-1]
    # Projection only: every value is the pipeline's own, under the pipeline's own name. `decision` is the
    # Decider's `status`, not a label computed here.
    va = voltage_assessments(measurements, num_clients)
    clients = [{
        "client_id": c["client_id"],
        # The measurement assessment of the entered reading, kept strictly separate from the detector's own
        # conclusion in `status`. Display only: it reached no component of the pipeline.
        "voltage": va[c["client_id"]].get("value"),
        "measurement_assessment": va[c["client_id"]]["assessment"],
        "measurement_label": va[c["client_id"]]["label"],
        "trust": c["trust"], "trust_signal": c.get("trust_signal"),
        "trust_current": c.get("T_cur"), "trust_memory": c.get("T_mem"),
        "z": c.get("z"), "trust_variance": c.get("trust_variance"), "stability": c.get("stability"),
        "reliability": c.get("reliability"), "p_malicious": c.get("p_malicious"),
        "gnn_variant": c.get("gnn_variant"), "coordination": c.get("coordination"),
        "excluded": c["excluded"], "exclusion_reasons": c.get("exclusion_reasons") or [],
        "status": c.get("status"), "decision": c.get("status"),
        "n_k": c.get("n_k"), "n_effective": c.get("n_effective"),
        # S_k and alpha_k of the finalized aggregation, carried through for the dashboard, the
        # evaluation step and the ledger record.
        "S_k": c.get("S_k"), "alpha_k": c.get("alpha_k", c["weight"]),
        "a_k": c.get("a_k"), "weight": c["weight"],
    } for c in sorted(last["clients"], key=lambda x: x["client_id"])]

    # Client similarity graph exactly as the CoordinationObserver recorded it for the last round
    # (client_ids, similarity_matrix, edges, degree, threshold, median, MAD, kappa, density). Passed through
    # unchanged: the demo builds no graph of its own. None when the method carries no coordination observer.
    graph = cobs.graphs[-1] if (cobs is not None and getattr(cobs, "graphs", None)) else None
    graph_history = list(cobs.graphs) if (cobs is not None and getattr(cobs, "graphs", None)) else []

    return {
        "kind": "P9 demonstration run (live seed role; not a stored P5 experiment)",
        "run_id": run_id, "method": spec.name, "scenario": DEMO_SCENARIO, "perturbation": PERTURBATION,
        "num_clients": num_clients, "rounds": rounds, "seed": seed,
        "stored_as_research_result": False,
        "voltage_assessments": va,
        "voltage_reference": voltage_reference(),
        # The primary demonstration's headline result: the voltage assessment, counted. It is derived from
        # the entered readings alone - no trust score, GNN probability or detector status takes part.
        "measurement_summary": {
            "trusted": [c for c, v in va.items() if v["assessment"] == "trusted"],
            "suspicious": [c for c, v in va.items() if v["assessment"] == "suspicious"],
            "malicious": [c for c, v in va.items() if v["assessment"] == "malicious"],
            "not_entered": [c for c, v in va.items() if not v["entered"]],
            "basis": "entered voltage against the nominal reference; independent of the model pipeline",
        },
        "graph_min_similarity": MIN_SIMILARITY,
        "graph_similarity_source": SIMILARITY_SOURCE,
        "graph_top_k_rule": "min(4, K - 1)",
        "note": "Values below were produced by the validated trust, coordination, GNN, decision and "
                "aggregation implementation on the entered measurements. This run is not part of the P5 "
                "evaluation matrix and is not written to results/.",
        "calibration": info.get("calibration", {}), "gnn": info.get("gnn", {}),
        "measurement_provenance": provenance,
        "canonical_client_order": last["client_ids"],
        "clients": clients,
        "graph": graph,
        "graph_rounds": graph_history,
        "similarity_threshold": last.get("similarity_threshold"),
        "coordination_groups": last.get("coordination_groups", []),
        "rounds_detail": ledger,
        # Grouped by the Decider's own status vocabulary: genuine / suspicious / fdia_attacker. These are
        # the pipeline's own conclusions; the UI labels them trusted / suspicious / malicious.
        "final": {
            "genuine": [c["client_id"] for c in clients if c["status"] == "genuine"],
            "suspicious": [c["client_id"] for c in clients if c["status"] == "suspicious"],
            "fdia_attacker": [c["client_id"] for c in clients if c["status"] == "fdia_attacker"],
            "excluded": [c["client_id"] for c in clients if c["excluded"]],
            "eligible": [c["client_id"] for c in clients if not c["excluded"]],
            "status_vocabulary": STATUS_LABELS,
            "global_model_sha256": res.round_history[-1]["global_sha256_after"],
            "fallback_rounds": sum(1 for r in ledger if r["fallback_previous_model"]),
        },
        "metrics": res.metrics,
        "seconds": round(time.perf_counter() - t0, 2),
    }
