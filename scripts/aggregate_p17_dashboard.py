"""Build the final research dashboard's payload from the frozen P17 evidence. Read-only at the source.

This is the ONLY reader of the P17 artifacts for the final dashboard, and it writes to ONE new place:
``results/p17/dashboard/final_evidence.json``. It reruns nothing, recomputes no metric and copies no
value out of P5, P14, the M1-M8 ladder, the 12-feature GNN, the old trust engine, the old ``> 0.8``
graph rule or the old capped/exclusion aggregation.

The payload carries its own provenance stanza and an explicit list of the evidence the frozen
experiment does not contain, so the dashboard can mark those as unavailable rather than substituting a
zero, an approximation or a superseded value.

Usage: PYTHONPATH=src python scripts/aggregate_p17_dashboard.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fdia.analysis.matrix_analysis import (  # noqa: E402
    LABELS, METHOD_ORDER, OUT_DIR, PRIMARY_SCOPE, load, split)

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / OUT_DIR
ANALYSIS = ROOT / "results/p17/analysis"
OUT = ROOT / "results/p17/dashboard/final_evidence.json"
SCHEMA = "fdia-p17-final-dashboard-v1"

#: Component versions of the finalized architecture, so the dashboard can state what produced the
#: numbers it shows without the page having to assert it from memory.
ARCHITECTURE = {
    "trust": "voltage trust: T_k = 1/(1+D_k), D_k = mean|V_i - 230| over the client's own local "
             "training records",
    "similarity": "5-round rolling pairwise cosine over the client model updates",
    "graph": "dynamic weighted client graph, eligibility >= 0.30 inclusive, "
             "per-source top-K = min(4, K-1)",
    "gnn": "client-level 2-layer edge-weighted GCN on exactly 3 node features "
           "[T_k, ||dW_k||2, recent_similarity_k]",
    "aggregation": "S_k = T_k (1 - P_k), alpha_k = S_k / sum_j S_j; no sample-count weighting, "
                   "no cap, no hard exclusion",
}

#: Evidence the frozen experiment does not contain. The dashboard renders each of these with its
#: marker; none of them is ever replaced by a zero or an inferred substitute.
UNAVAILABLE = [
    {"item": "Blockchain ledger over the final 312-run matrix",
     "reason": "every matrix run records ledger: null -- no chain is built for a matrix run, and "
               "tamper-evidence is demonstrated separately rather than measured as an ML metric",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Per-round aggregation weights for Standard FedAvg",
     "reason": "only the final round's weights are persisted for that method",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Per-round aggregation weights for FedAvg + Trust",
     "reason": "only the final round's weights are persisted for that method",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Full K x K client similarity matrix",
     "reason": "the stored graph keeps the selected edges only; pairs that were eligible but not "
               "selected are not persisted",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Attacker fraction of 10%",
     "reason": "not a dimension of the frozen matrix, which sweeps 20%, 30% and 40%",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Clean (no-attack) scenario",
     "reason": "the frozen matrix contains no no-attack cell",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Shifted / distribution-shift evaluation",
     "reason": "the frozen matrix has no shifted-test family",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Reproducibility study over the final experiment",
     "reason": "would require re-executing runs; the experiment is frozen and nothing is rerun",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
    {"item": "Component-level ablation inside the detection bundle",
     "reason": "the rolling cosine, the dynamic graph, the GNN and the (1 - P_k) factor change "
               "together in the one step the experiment contains; no run isolates any of them",
     "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
]

#: The scientific boundaries the pages must respect, carried in the payload so the wording and the
#: data travel together and a page cannot drift from them silently.
CLAIM_BOUNDARIES = {
    "headline": "the strongest federated approach in the evaluated primary configurations",
    "versus_centralized": "the proposed method does not outperform the centralized MLP: the paired "
                          "difference in F1 is bounded within +/-0.014 at cell level, the "
                          "per-configuration median favours the centralized model, and no claim of "
                          "superiority over it is made",
    "detection_bundle": "the +0.0320 F1 step is evidence for the detection bundle as a whole -- "
                        "rolling cosine + dynamic graph + 3-feature GNN + (1 - P_k) aggregation "
                        "factor -- and not for the GNN, the graph, the cosine or the aggregation "
                        "factor individually",
    "ablation_split": "the 22.4% / 77.6% split is arithmetic over the two measured steps, not an "
                      "attribution to five components",
    "gnn": "moderate and uneven client-level attribution",
    "attacker_fraction": "stability across the evaluated 20-40% sweep, not universal robustness",
    "convergence": "validation accuracy improves monotonically and is still plateauing at round 30; "
                   "convergence by round 30 is not claimed",
    "coordinated_similarity": "that coordinated attackers are the better-connected nodes is a "
                              "measured observation; that this is why the client-level detector "
                              "fails against them remains an explicitly labelled hypothesis",
    "trust": "voltage trust is a static per-client prior computed from the client's own local "
             "measurements; it does not evolve across rounds and is not presented as a round-level "
             "signal",
    "ledger": "the 312 matrix runs hold no blockchain record; the live final-architecture "
              "demonstration is a separate surface and is never presented as a stored research "
              "result",
}


#: The six attacked scenarios of the frozen primary matrix, in the order the dashboard lists them.
SCENARIOS = ("A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy")


def scenario_definitions(root: Path) -> dict:
    """Each scenario's own definition, taken from the project's canonical presets.

    Nothing here is written by hand or inferred from a scenario's name. `description` is a verbatim
    slice of the preset file's own first comment line, and `attack` is the configuration that
    `p17_matrix.canonical_attack` resolves for that scenario -- the same object the frozen experiment
    used to build the attack. `matrix_config.json` already records `config/scenarios/` as the source
    of these definitions, so this reads the files that source names.
    """
    from src.fdia.pipeline.p17_matrix import canonical_attack  # local: keeps the import cost here

    out = {}
    for name in SCENARIOS:
        preset = root / f"config/scenarios/{name}.yaml"
        if not preset.is_file():
            raise SystemExit(f"canonical scenario preset missing: {preset.relative_to(root)}")
        comment = next((ln.lstrip("# ").rstrip() for ln in preset.read_text().splitlines()
                        if ln.lstrip().startswith("#")), None)
        if not comment:
            raise SystemExit(f"{preset.relative_to(root)} carries no descriptive comment")
        # The preset's comment ends with the project's own provenance tag, e.g. "[REC preset]". The
        # text before that tag is the description; the whole line is kept beside it, unedited.
        description = comment.split("[")[0].strip().rstrip(".")
        a = canonical_attack(root, name).model_dump(mode="json")
        attack = {k: a[k] for k in ("type", "base_primitive", "num_attackers", "attacker_fraction",
                                    "start_round", "end_round") if k in a}
        if a.get("type") == "coordinated":
            attack["coordinated"] = a.get("coordinated")
        if a.get("type") == "on_off" or (a.get("coordinated") or {}).get("on_off"):
            attack["on_off"] = a.get("on_off")
        if "stealthy" in (a.get("type"), a.get("base_primitive")):
            attack["stealthy"] = a.get("stealthy")
        out[name] = {"scenario": name, "description": description, "source_comment": comment,
                     "source": f"config/scenarios/{name}.yaml", "attack": attack}
    return out


def _read(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"required artifact missing: {path.relative_to(ROOT)}")
    return json.loads(path.read_text())


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def build() -> dict:
    runs = load(ROOT)
    primary, degenerate = split(runs)
    analysis = _read(ANALYSIS / "analysis.json")
    evidence = _read(ANALYSIS / "evidence_audit.json")
    config = _read(MATRIX / "matrix_config.json")
    log = _read(MATRIX / "execution_log.json")

    # Refuse to write anything if the frozen experiment is not the one this payload claims to show.
    digests = {r["test_set_sha256"] for r in runs}
    if len(runs) != 312 or len(primary) != 276 or len(degenerate) != 36:
        raise SystemExit(f"unexpected experiment shape: {len(runs)}/{len(primary)}/{len(degenerate)}")
    if len(digests) != 1 or None in digests:
        raise SystemExit(f"the runs do not share one test-set digest: {digests}")
    if sum(len(r["methods"]) for r in runs) != 1248:
        raise SystemExit("expected 1,248 method runs")
    # The parts of the protocol that must be identical in every run. The rest of a run's protocol
    # names that run's own cell (scenario, partition, seed, fraction, client count) and differs by
    # design, so comparing whole protocols would be meaningless.
    SHARED_KEYS = ("records", "train", "validation", "test", "model", "rounds",
                   "decision_threshold", "test_used_for")
    protocols = {json.dumps({k: r["protocol"][k] for k in SHARED_KEYS}, sort_keys=True)
                 for r in runs}
    if len(protocols) != 1:
        raise SystemExit(f"the runs do not share one protocol: {sorted(protocols)}")
    shared = {k: runs[0]["protocol"][k] for k in SHARED_KEYS}

    degenerate_ids = sorted(r["experiment_id"] for r in degenerate)

    payload = {
        "schema": SCHEMA,
        "provenance": {
            "experiment": "P17 frozen 312-configuration four-method experiment",
            "configurations": len(runs), "method_runs": 1248,
            "primary_configurations": len(primary),
            "degenerate_configurations": len(degenerate),
            "degeneracy_rule": "attacker_count > client_count / 2 (attacker_majority); excluded from "
                               "every primary figure and reported separately",
            "degenerate_experiment_ids": degenerate_ids,
            "seeds": sorted({r["seed"] for r in runs}),
            "test_set_sha256": sorted(digests)[0],
            "primary_scope": PRIMARY_SCOPE,
            "primary_scope_definition": "150 held-out original records + 150 derived attack records; "
                                        "the classes are balanced, so accuracy is interpretable",
            "protocol_identical_across_runs": len(protocols) == 1,
            "architecture": ARCHITECTURE,
            "source_artifacts": [
                _rel(MATRIX / "runs") + "/*.json (312 files)",
                _rel(MATRIX / "matrix_config.json"), _rel(MATRIX / "execution_log.json"),
                _rel(ANALYSIS / "analysis.json"), _rel(ANALYSIS / "evidence_audit.json"),
                "config/scenarios/*.yaml (the canonical scenario definitions the experiment used, "
                "as matrix_config.json's scenario_mapping already records)"],
            "generated_by": _rel(Path(__file__)),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "execution": {"started": log.get("started"), "finished": log.get("finished"),
                          "total_seconds": log.get("total_seconds"),
                          "completed_configurations": log.get("completed_configurations")},
            "excludes": "no value in this payload comes from P5, P14, the M1-M8 ladder, the "
                        "12-feature GNN, the update-deviation trust engine, the fixed 0.8 graph rule "
                        "or the capped/exclusion aggregation rule",
        },
        "claim_boundaries": CLAIM_BOUNDARIES,
        "protocol": shared,
        "design": {k: config[k] for k in ("dimensions", "scenario_mapping", "configurations",
                                          "method_runs", "scenario_fraction_cells",
                                          "degeneracy_rule", "client_count_override")},
        "methods": {m: {"label": LABELS[m],
                        "rule": config["methods"][m] if m in config.get("methods", {}) else None,
                        "family": ("centralized" if m == "centralized" else
                                   "proposed" if m == "proposed" else "federated_baseline")}
                    for m in METHOD_ORDER},
        "overall": analysis["A_overall_primary"],
        "pairwise": analysis["B_pairwise"],
        "ablation": {"steps": evidence["valid_ablation_steps"],
                     "not_isolated": evidence["not_isolated_by_any_valid_experiment"],
                     "what_the_four_methods_wire": evidence["what_the_four_methods_wire"],
                     "cell_level_intervals": evidence["cell_level_intervals"],
                     "equivalence_bound_vs_centralized":
                         evidence["equivalence_bound_vs_centralized"]},
        "scenario": analysis["C_scenario"],
        "scenario_definitions": scenario_definitions(ROOT),
        "client_count": analysis["D_client_count"],
        "partition": analysis["E_partition"],
        "gnn": analysis["F_gnn"],
        "mechanism": analysis["G_trust_and_aggregation"],
        # The aggregate graph statistics (H_graph) and the cross-configuration convergence summary
        # (I_convergence) are deliberately NOT carried here. The approved pages present the graph and
        # the round-by-round validation per configuration, from /api/evaluation/final/run, so an
        # aggregate copy would be payload nobody reads. Both remain in results/p17/analysis.
        "stress": analysis["J_degenerate_stress"],
        "conclusion": analysis["K_conclusion"],
        "integrity": {
            "matrix_ledger": None,
            "matrix_ledger_note": next((r["methods"]["proposed"].get("ledger_note") for r in runs
                                        if r["methods"]["proposed"].get("ledger_note")), None),
            "runs_with_a_ledger": sum(1 for r in runs
                                      for m in r["methods"].values() if m.get("ledger")),
            "statement": "all 312 configurations record ledger: null. The hash-linked audit ledger is "
                         "demonstrated live on the final architecture through the demonstration "
                         "surface, and historically at scale over the earlier runs. Neither is a "
                         "stored result of this experiment.",
            "live_demonstration": {
                "where": "the demonstration flow on the main dashboard",
                "architecture": "final",
                "stored_as_research_result": False,
                "note": "built live in memory for the run an examiner starts; includes the tamper "
                        "demonstration"},
            "historical_scale_evidence": {
                "where": "the historical stored-run views",
                "architecture": "superseded (P5/M8)",
                "note": "the hash-linking design is architecture-independent; the runs it chains are "
                        "superseded and it supports no final research claim"},
        },
        "unavailable": UNAVAILABLE,
        # The selector on the mechanism page needs an identifier and whether the configuration is
        # attacker-majority, and nothing else: each run's own dimensions, attacker count and artifact
        # path travel with that run's detail response. Carrying them twice would add about 60 KB of
        # duplication to every load of the dashboard.
        "configurations": [{"experiment_id": r["experiment_id"],
                            "degenerate_configuration": r["degenerate_configuration"]}
                           for r in runs],
        "representative_configuration": _representative(primary),
    }
    # A primary figure must never carry a degenerate configuration's id.
    for block in ("overall", "pairwise", "scenario", "client_count", "partition", "ablation"):
        text = json.dumps(payload[block])
        for eid in degenerate_ids:
            if eid in text:
                raise SystemExit(f"{eid} leaked into the primary block {block}")
    return payload


def _representative(primary: list[dict]) -> str:
    """One primary configuration, chosen deterministically, for the mechanism page's default view.

    The choice is by sorted experiment id among the mid-size IID cells, so it is stable across builds
    and is not selected by any metric.
    """
    candidates = sorted(r["experiment_id"] for r in primary
                        if r["client_count"] == 10 and r["partition"] == "iid" and r["seed"] == 100)
    return candidates[0] if candidates else sorted(r["experiment_id"] for r in primary)[0]


def main() -> int:
    payload = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"wrote {_rel(OUT)} ({OUT.stat().st_size / 1024:.0f} KB)")
    print(f"  {payload['provenance']['configurations']} configurations, "
          f"{payload['provenance']['primary_configurations']} primary, "
          f"{payload['provenance']['degenerate_configurations']} degenerate")
    print(f"  representative configuration: {payload['representative_configuration']}")
    print(f"  unavailable evidence items: {len(payload['unavailable'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
