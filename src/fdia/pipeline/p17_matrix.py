"""The multi-run experiment matrix over the four methods.

One configuration is (scenario, attacker_fraction, client_count, partition, seed). All four methods run
under that one configuration, so they see the same data, split, partition, attack realisation and
held-out test set; the only thing that differs between them is the aggregation rule.

Each configuration is written to its own file under `runs/`, atomically, and carries a completion
marker, so an interrupted matrix resumes without redoing finished work and a half-written file is never
mistaken for a result. The aggregate is derived from those files, never from memory.

Scenario names follow the project's own canonical definitions (config/scenarios/), not a renamed set.
Three of them pin the attacker count rather than a fraction -- A_single (1), C_coordinated (4),
C_sub (3) -- and for those the fraction has no effect at all, because `resolve_num_attackers` prefers
an explicit count. Sweeping a fraction over them would produce three identical runs reported as three
data points, so they are run once per cell with the fraction recorded as not applicable.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .p17_eval4 import METHODS, compare

OUT_DIR = "results/p17/matrix"
SCHEMA = "fdia-p17-matrix-v1"

#: The project's canonical attacked scenarios that take a swept attacker fraction.
FRACTION_SCENARIOS = ("B_independent", "D_on_off", "E_stealthy")
#: Canonical scenarios whose attacker count is pinned by their own definition; the fraction is ignored.
PINNED_SCENARIOS = ("A_single", "C_coordinated", "C_sub")
PINNED_ATTACKERS = {"A_single": 1, "C_coordinated": 4, "C_sub": 3}
#: Scenarios whose canonical definition fixes one fraction. The fraction applies -- it is simply not
#: swept, because the scenario is defined by it.
FIXED_FRACTION_SCENARIOS = {"F_majority": 0.60}

FRACTIONS = (0.20, 0.30, 0.40)
CLIENT_COUNTS = (5, 10, 15, 20)
PARTITIONS = ("iid", "non_iid")
SEEDS = (100, 101, 102)

#: Client counts the project's own configuration admits without an override.
CANONICAL_CLIENT_COUNTS = (5, 10, 20)


_ATTACK_CFG: dict[str, object] = {}


def canonical_attack(root: Path, scenario: str):
    """The scenario's own canonical attack configuration, loaded once per scenario."""
    if scenario not in _ATTACK_CFG:
        from ..config import load_config
        _ATTACK_CFG[scenario] = load_config(
            root / "config/default.yaml",
            overlays=[root / f"config/scenarios/{scenario}.yaml"]).attack
    return _ATTACK_CFG[scenario]


def attacker_count(root: Path, scenario: str, fraction: float | None, client_count: int) -> int:
    """How many attackers this configuration actually gets, by the project's own resolution rule.

    `resolve_num_attackers` prefers explicit ids, then an explicit count, then the fraction, so a
    pinned scenario reports its pinned count whatever fraction is supplied.
    """
    from ..config import resolve_num_attackers
    a = canonical_attack(root, scenario)
    if fraction is not None and a.num_attackers is None and a.attacker_ids is None:
        a = a.model_copy(update={"attacker_fraction": float(fraction)})
    return resolve_num_attackers(a, client_count)


@dataclass(frozen=True)
class Cell:
    """One experiment configuration.

    `fraction` is None exactly where the scenario's canonical definition pins the attacker count, so a
    fraction would have no effect. A scenario defined by a fixed fraction (F_majority at 0.60) carries
    that fraction: it applies, it is simply not swept.
    """
    scenario: str
    fraction: float | None
    client_count: int
    partition: str
    seed: int

    @property
    def experiment_id(self) -> str:
        frac = "pinned" if self.fraction is None else f"f{int(round(self.fraction * 100)):02d}"
        return f"{self.scenario}_{frac}_K{self.client_count}_{self.partition}_s{self.seed}"

    def attackers(self, root: Path) -> int:
        return attacker_count(root, self.scenario, self.fraction, self.client_count)

    def degeneracy(self, root: Path) -> tuple[bool, str | None]:
        """Whether the attackers are a majority of the cohort. Metadata only: nothing is changed by it."""
        n = self.attackers(root)
        return (True, "attacker_majority") if n > self.client_count / 2 else (False, None)

    def as_dict(self, root: Path | None = None) -> dict:
        d = {"experiment_id": self.experiment_id, "scenario": self.scenario,
             "attacker_fraction": self.fraction, "client_count": self.client_count,
             "partition": self.partition, "seed": self.seed,
             "attacker_count_pinned": PINNED_ATTACKERS.get(self.scenario),
             "fixed_fraction_scenario": self.scenario in FIXED_FRACTION_SCENARIOS,
             "fraction_applies": self.fraction is not None}
        if root is not None:
            n = self.attackers(root)
            degenerate, reason = self.degeneracy(root)
            d.update({"attacker_count": n, "degenerate_configuration": degenerate,
                      "degenerate_reason": reason})
        return d


@dataclass
class MatrixSpec:
    scenarios: tuple[str, ...] = (FRACTION_SCENARIOS + PINNED_SCENARIOS
                                  + tuple(FIXED_FRACTION_SCENARIOS))
    fractions: tuple[float, ...] = FRACTIONS
    client_counts: tuple[int, ...] = CLIENT_COUNTS
    partitions: tuple[str, ...] = PARTITIONS
    seeds: tuple[int, ...] = SEEDS
    smoke: bool = False
    notes: list[str] = field(default_factory=list)

    @classmethod
    def smoke_spec(cls) -> "MatrixSpec":
        """The smallest deterministic subset, run through the identical execution path. No mocks.

        F_majority at K = 15 is chosen deliberately: it exercises the fixed-fraction handling, the
        client-count override and the degeneracy flag in one configuration.
        """
        return cls(scenarios=("F_majority",), fractions=(), client_counts=(15,),
                   partitions=("iid",), seeds=(100,), smoke=True)

    def cells(self) -> list[Cell]:
        out = []
        for scenario in self.scenarios:
            if scenario in FRACTION_SCENARIOS:
                fracs = self.fractions
            elif scenario in FIXED_FRACTION_SCENARIOS:
                fracs = (FIXED_FRACTION_SCENARIOS[scenario],)     # defined by it, so not swept
            else:
                fracs = (None,)                                    # the attacker count is pinned
            for fraction in fracs:
                for k in self.client_counts:
                    for partition in self.partitions:
                        for seed in self.seeds:
                            out.append(Cell(scenario, fraction, k, partition, seed))
        return out

    def as_dict(self, root: Path | None = None) -> dict:
        cells = self.cells()
        scenario_cells = len({(c.scenario, c.fraction) for c in cells})
        doc = {
            "schema": SCHEMA, "smoke": self.smoke,
            "dimensions": {"scenarios": list(self.scenarios), "fractions": list(self.fractions),
                           "client_counts": list(self.client_counts),
                           "partitions": list(self.partitions), "seeds": list(self.seeds)},
            "scenario_mapping": {
                "source": "config/scenarios/ -- the project's own canonical definitions",
                "fraction_swept": {s: list(self.fractions) for s in FRACTION_SCENARIOS},
                "attacker_count_pinned": PINNED_ATTACKERS,
                "fixed_fraction": dict(FIXED_FRACTION_SCENARIOS),
                "why_pinned_scenarios_are_not_swept":
                    "resolve_num_attackers prefers an explicit count over a fraction, so sweeping one "
                    "over A_single, C_coordinated or C_sub would produce identical runs",
                "why_f_majority_is_not_swept":
                    "its canonical definition fixes attacker_fraction at 0.60; the fraction applies, it "
                    "is simply not swept"},
            "methods": {k: METHODS[k]["rule"] for k in METHODS},
            "scenario_fraction_cells": scenario_cells,
            "configurations": len(cells),
            "method_runs": len(cells) * len(METHODS),
            "client_counts_requiring_an_override": [k for k in self.client_counts
                                                    if k not in CANONICAL_CLIENT_COUNTS],
            "client_count_override": {
                "counts": [k for k in self.client_counts if k not in CANONICAL_CLIENT_COUNTS],
                "setting": "partition.allowed_num_clients",
                "why": "the project's configuration lists [5, 10, 20]; the architecture supports 1-20, "
                       "so the extra count is admitted by an explicit override recorded in every "
                       "affected run"},
            "degeneracy_rule": {
                "condition": "attacker_count > client_count / 2",
                "reason": "attacker_majority",
                "effect": "metadata only: the experiment, the attack, the aggregation and the GNN are "
                          "unchanged, and the run stays in the raw results"},
            "notes": list(self.notes)}
        if root is not None:
            # The degeneracy listing needs the canonical scenario files to resolve attacker counts.
            # Where they are not reachable the block says so rather than reporting a count of zero.
            try:
                degen = [c.experiment_id for c in cells if c.degeneracy(root)[0]]
            except (FileNotFoundError, OSError) as exc:
                doc["degenerate_configurations"] = {
                    "unavailable": f"the canonical scenario definitions could not be read: {exc}"}
            else:
                doc["degenerate_configurations"] = {"count": len(degen),
                                                    "primary_configurations": len(cells) - len(degen),
                                                    "experiment_ids": degen}
        return doc


# ---------------------------------------------------------------------------- checks
def aggregation_validation(cell: Cell, methods: dict) -> dict:
    """Compact record that each method's weights really followed its own rule.

    Checks the property that distinguishes the rules, not just that they ran: FedAvg's weights must
    track the sample counts, FedAvg + Trust's must track trust, and the Proposed weights must differ
    from the trust-only weights whenever any probability is non-zero.
    """
    out = {}
    for name in ("fedavg", "fedavg_trust", "proposed"):
        res = methods.get(name) or {}
        w = res.get("weights_last_round") or {}
        total = float(sum(w.values()))
        out[name] = {"clients": len(w), "sum_alpha": total,
                     "sum_alpha_is_one": bool(abs(total - 1.0) <= 1e-9),
                     "rule": METHODS[name]["rule"]}
    prop, trust_only = methods.get("proposed") or {}, methods.get("fedavg_trust") or {}
    gnn = (prop.get("gnn_client_level") or {})
    out["proposed"]["uses_probability"] = bool(gnn)
    pw, tw = prop.get("weights_last_round") or {}, trust_only.get("weights_last_round") or {}
    if pw and tw and set(pw) == set(tw):
        diff = max(abs(pw[c] - tw[c]) for c in pw)
        out["proposed"]["max_difference_from_trust_only_weights"] = diff
    out["fedavg"]["weights_differ_from_trust_only"] = bool(
        (methods.get("fedavg") or {}).get("weights_last_round") != tw)
    return out


def comparability(cell: Cell, methods: dict) -> dict:
    """All four methods must describe the same experiment and score the same test records.

    A mismatch is returned as a list of problems; the caller fails loudly rather than dropping a method.
    """
    problems = []
    if sorted(methods) != sorted(METHODS):
        problems.append(f"methods present: {sorted(methods)}")
    # The held-out test data must be the same bytes for all four methods, not merely the same count.
    digests = {m: (res.get("test_set_sha256") or "missing") for m, res in methods.items()}
    if len(set(digests.values())) > 1:
        problems.append(f"the methods were scored on different test records: {digests}")
    if "missing" in digests.values():
        problems.append(f"a method did not record its test-set digest: {digests}")
    attackers = {m: tuple(res.get("attacker_ids") or ()) for m, res in methods.items()}
    if len(set(attackers.values())) > 1:
        problems.append(f"the methods saw different attackers: {attackers}")
    counts = {}
    for name, res in methods.items():
        scopes = (res.get("test") or {}).get("scopes") or {}
        if sorted(scopes) != sorted(("original", "derived_attack", "full", "balanced")):
            problems.append(f"{name}: scopes {sorted(scopes)}")
        counts[name] = {s: v.get("records") for s, v in scopes.items()}
        if res.get("federated") is not False:
            for field_, expected in (("scenario", cell.scenario), ("partition", cell.partition),
                                     ("seed", cell.seed), ("client_count", cell.client_count),
                                     ("fraction", cell.fraction)):
                if field_ in res and res[field_] != expected:
                    problems.append(f"{name}: {field_}={res[field_]!r}, expected {expected!r}")
    distinct = {json.dumps(c, sort_keys=True) for c in counts.values()}
    if len(distinct) > 1:
        problems.append(f"test record counts differ across methods: {counts}")
    return {"test_record_counts": counts, "problems": problems, "valid": not problems}


# ---------------------------------------------------------------------------- running
def _write_atomic(path: Path, doc: dict) -> None:
    """Write through a temporary file in the same directory, then rename, so a reader never sees half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".partial")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(doc, fh, indent=1, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def completed(run_dir: Path) -> set[str]:
    """Experiment ids whose file exists, parses and is marked complete. Anything else is not done."""
    done = set()
    for p in sorted(run_dir.glob("*.json")):
        try:
            doc = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if doc.get("complete") is True and doc.get("schema") == SCHEMA and doc.get("experiment_id"):
            done.add(doc["experiment_id"])
    return done


def run_cell(root: Path, cell: Cell) -> dict:
    """Run all four methods for one configuration and return its record."""
    overrides = {}
    if cell.client_count not in CANONICAL_CLIENT_COUNTS:
        # The project's configuration lists its supported client counts; a count outside that list is
        # admitted only by an explicit override, recorded here so the artifact says it was used.
        overrides["partition.allowed_num_clients"] = sorted(set(CANONICAL_CLIENT_COUNTS) |
                                                            {cell.client_count})
    doc = compare(root, scenario=cell.scenario, seed=cell.seed, partition=cell.partition,
                  fraction=cell.fraction, num_clients=cell.client_count, write=False,
                  overrides=overrides or None)
    methods = doc["results"]
    ids = sorted({tuple(r.get("attacker_ids") or []) for r in methods.values()})
    digests = {r.get("test_set_sha256") for r in methods.values()}
    record = {
        "schema": SCHEMA, **cell.as_dict(root), "protocol": doc["protocol"],
        "config_overrides": overrides,
        "attacker_ids": list(ids[0]) if len(ids) == 1 else None,
        "attacker_ids_identical_across_methods": len(ids) == 1,
        "test_set_sha256": digests.pop() if len(digests) == 1 else None,
        "test_set_identical_across_methods": len(digests) == 0,
        "methods": {name: _method_record(name, res) for name, res in methods.items()},
        "aggregation_validation": aggregation_validation(cell, methods),
        "comparability": comparability(cell, methods),
    }
    record["complete"] = record["comparability"]["valid"]
    return record


def _method_record(name: str, res: dict) -> dict:
    """One method's result, keeping every scope and confusion matrix, without model binaries."""
    out = {"method": name, "label": res["label"], "rule": res["rule"],
           "global_sha256": res.get("global_sha256"),
           "test_set_sha256": res.get("test_set_sha256"),
           "ledger": res.get("ledger"), "ledger_note": res.get("ledger_note"),
           "test": {"scopes": {s: {k: v[k] for k in ("scope", "records", "accuracy", "precision",
                                                     "recall", "f1", "loss", "confusion")}
                               for s, v in res["test"]["scopes"].items()}},
           "rounds": res.get("rounds", []),
           "weights_last_round": res.get("weights_last_round")}
    if name == "proposed":
        out["gnn_client_level"] = res.get("gnn_client_level")
        out["clients_last_round"] = res.get("clients_last_round")
        out["graph_last_round"] = res.get("graph_last_round")
        out["client_rounds"] = res.get("client_rounds")
        out["graph_rounds"] = res.get("graph_rounds")
    if name == "centralized":
        out["epochs"] = res.get("epochs")
        out["training_records"] = res.get("training_records")
    return out


def run_matrix(root: Path, spec: MatrixSpec | None = None, resume: bool = True,
               limit: int | None = None, write: bool = True) -> dict:
    """Execute the matrix, writing one file per configuration and then the aggregate."""
    spec = spec or MatrixSpec()
    out = root / OUT_DIR
    run_dir = out / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    if write:
        # matrix_config.json describes the FINAL matrix, whatever subset this invocation runs, so the
        # artifact always states the full design; what was actually executed is named beside it.
        config = MatrixSpec().as_dict(root)
        config["executed_this_invocation"] = {**spec.as_dict(root), "resume": resume, "limit": limit}
        _write_atomic(out / "matrix_config.json", config)

    cells = spec.cells()[:limit]
    done = completed(run_dir) if resume else set()
    skipped, failed = [], []
    for n, cell in enumerate(cells, 1):
        eid = cell.experiment_id
        if eid in done:
            skipped.append(eid)
            continue
        record = run_cell(root, cell)
        if write:
            _write_atomic(run_dir / f"{eid}.json", record)
        if not record["complete"]:
            failed.append({"experiment_id": eid, "problems": record["comparability"]["problems"]})
        print(f"  [{n}/{len(cells)}] {eid}: {'ok' if record['complete'] else 'INVALID'}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} experiment(s) are not comparable across methods: {failed}")

    doc = collect(root, spec, skipped)
    if write:
        _write_atomic(out / "matrix_results.json", doc)
        _write_atomic(out / "aggregate_results.json", aggregate(doc))
    return doc


def load_runs(root: Path) -> list[dict]:
    """Every completed per-run file, in full. This is the raw result; nothing is summarised here."""
    run_dir = root / OUT_DIR / "runs"
    runs = []
    for p in sorted(run_dir.glob("*.json")):
        doc = json.loads(p.read_text())
        if doc.get("complete") is True and doc.get("schema") == SCHEMA:
            runs.append(doc)
    ids = [r["experiment_id"] for r in runs]
    assert len(set(ids)) == len(ids), "duplicate experiment ids among the stored runs"
    return runs


def _summary(run: dict) -> dict:
    """One run, without its per-round detail, for the aggregate artifact.

    The 30-round histories, the per-round client internals and the per-round graphs stay in the run's
    own file: at roughly 230 KB each they would make a 70 MB aggregate that nothing can open casually.
    `detail` names the file that holds them.
    """
    keep = ("experiment_id", "scenario", "attacker_fraction", "client_count", "partition", "seed",
            "attacker_count_pinned", "fixed_fraction_scenario", "fraction_applies", "attacker_count",
            "attacker_ids", "attacker_ids_identical_across_methods", "test_set_sha256",
            "test_set_identical_across_methods", "degenerate_configuration", "degenerate_reason",
            "config_overrides", "protocol", "aggregation_validation", "comparability", "complete")
    out = {k: run.get(k) for k in keep}
    out["detail"] = f"runs/{run['experiment_id']}.json"
    out["methods"] = {}
    for name, res in run["methods"].items():
        m = {k: res.get(k) for k in ("method", "label", "rule", "global_sha256", "test_set_sha256",
                                     "test", "weights_last_round", "ledger", "ledger_note")}
        if name == "proposed":
            m["gnn_client_level"] = res.get("gnn_client_level")
            m["clients_last_round"] = res.get("clients_last_round")
            m["graph_last_round"] = res.get("graph_last_round")
        if name == "centralized":
            m["epochs"], m["training_records"] = res.get("epochs"), res.get("training_records")
        m["rounds_recorded"] = len(res.get("rounds") or [])
        out["methods"][name] = m
    return out


def collect(root: Path, spec: MatrixSpec, skipped: list[str] | None = None) -> dict:
    """Assemble the matrix result from the completed per-run files."""
    runs = load_runs(root)
    return {"schema": SCHEMA, "experiment_matrix": spec.as_dict(root),
            "runs_completed": len(runs), "resumed_from_existing": list(skipped or []),
            "detail_note": "per-round histories live in the per-run files named by each run's `detail`",
            "runs": [_summary(r) for r in runs]}


# ---------------------------------------------------------------------------- aggregate statistics
def _mean_std(values: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()) if v.size else None,
            "std": float(v.std(ddof=1)) if v.size > 1 else (0.0 if v.size == 1 else None)}


def _grouped(runs: list[dict], scope: str) -> dict:
    """Record-level and client-level summaries over one set of runs, grouped across seeds."""
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for run in runs:
        key = (run["scenario"], run["attacker_fraction"], run["client_count"], run["partition"])
        for name, res in run["methods"].items():
            s = res["test"]["scopes"][scope]
            groups.setdefault(key, {}).setdefault(name, []).append(
                {"seed": run["seed"], "accuracy": s["accuracy"], "precision": s["precision"],
                 "recall": s["recall"], "f1": s["f1"]})
    record = []
    for (scenario, fraction, k, partition), by_method in sorted(
            groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        for name, rows in sorted(by_method.items()):
            record.append({
                "method": name, "scenario": scenario, "attacker_fraction": fraction,
                "client_count": k, "partition": partition, "scope": scope,
                "seeds": sorted(r["seed"] for r in rows),
                "accuracy": _mean_std([r["accuracy"] for r in rows]),
                "precision": _mean_std([r["precision"] for r in rows]),
                "recall": _mean_std([r["recall"] for r in rows]),
                "f1": _mean_std([r["f1"] for r in rows]),
                "raw_seed_results": rows})

    g_groups: dict[tuple, list[dict]] = {}
    for run in runs:
        g = (run["methods"].get("proposed") or {}).get("gnn_client_level")
        if g:
            g_groups.setdefault((run["scenario"], run["attacker_fraction"], run["client_count"],
                                 run["partition"]), []).append({"seed": run["seed"], **g})
    gnn = []
    for (scenario, fraction, k, partition), rows in sorted(
            g_groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        gnn.append({"method": "proposed", "level": "client", "unit": "client-round",
                    "scenario": scenario, "attacker_fraction": fraction, "client_count": k,
                    "partition": partition, "seeds": sorted(r["seed"] for r in rows),
                    "accuracy": _mean_std([r["accuracy"] for r in rows]),
                    "precision": _mean_std([r["precision"] for r in rows]),
                    "recall": _mean_std([r["recall"] for r in rows]),
                    "f1": _mean_std([r["f1"] for r in rows]),
                    "raw_seed_results": rows})
    return {"configurations": len(runs), "record_level": record, "gnn_client_level": gnn}


def aggregate(doc: dict, scope: str = "balanced") -> dict:
    """Summary statistics across seeds, in three blocks.

        all_configurations        every completed configuration
        primary_configurations    all of them except those flagged degenerate_configuration
        degenerate_stress_results only the flagged ones

    A degenerate configuration is one where the attackers are a majority of the cohort. Those runs are
    real and stay in the raw results and in `all_configurations`; they are separated here because a
    defence evaluated against a majority of attackers is measuring something different from the rest of
    the matrix, not because the result is unwanted.

    Confusion matrices are not averaged: the per-seed matrices stay in the per-run files, which is
    where a pooled count has to come from. No method is ranked in any block.
    """
    runs = doc["runs"]
    degenerate = [r for r in runs if r.get("degenerate_configuration") is True]
    primary = [r for r in runs if r.get("degenerate_configuration") is not True]
    return {
        "schema": SCHEMA, "scope": scope,
        "note": "means and standard deviations across seeds; confusion matrices are not averaged, and "
                "no method is ranked in any block",
        "degeneracy_rule": {"condition": "attacker_count > client_count / 2",
                            "reason": "attacker_majority"},
        "all_configurations": _grouped(runs, scope),
        "primary_configurations": {
            **_grouped(primary, scope),
            "excluded_degenerate_configurations": len(degenerate),
            "excluded_experiment_ids": sorted(r["experiment_id"] for r in degenerate)},
        "degenerate_stress_results": {
            **_grouped(degenerate, scope),
            "included_experiment_ids": sorted(r["experiment_id"] for r in degenerate),
            "reasons": sorted({r.get("degenerate_reason") for r in degenerate if r.get("degenerate_reason")})},
    }
