"""P3 verification: smoke calibrations, M6-logged runs for every scenario, reproducibility, kappa diagnostic.

Usage:  PYTHONPATH=src python scripts/verify_p3.py
SMOKE RESULTS — NOT FINAL EXPERIMENT RESULTS. The kappa diagnostic recomputes graphs offline from the persisted
similarity matrices for information only; it does not change the approved method or configuration.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdia.config import load_config                                       # noqa: E402
from fdia.coordination.graph import SimilarityGraph, relative_threshold    # noqa: E402
from fdia.coordination.group_size import min_group_size                    # noqa: E402
from fdia.coordination.peeling import find_dense_groups                    # noqa: E402
from fdia.pipeline.p0 import prepare                                       # noqa: E402
from fdia.pipeline.p2 import run_calibration                               # noqa: E402
from fdia.pipeline.p3 import run_coordination_calibration, run_m6          # noqa: E402

SCENARIOS = ["clean", "A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy", "F_majority"]
LABEL = "SMOKE RESULTS — NOT FINAL EXPERIMENT RESULTS"


def cfg(scenario, **ov):
    return load_config(ROOT / "config/default.yaml", [ROOT / f"config/scenarios/{scenario}.yaml"],
                       {"run.scenario": scenario, "seeds.run_seed": 100, **ov})


def digest(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name not in ("meta.json", "timings.json")}


def kappa_diagnostic(run_dir: Path, theta_rho: float, true_members: set[str], kappas) -> dict:
    out = {}
    for kappa in kappas:
        rounds_true_group, rounds_any_group, edges = 0, 0, []
        for f in sorted((run_dir / "coordination/graphs").glob("round_*.json")):
            g = json.loads(f.read_text())
            S = np.array(g["similarity_matrix"])
            theta, med, mad = relative_threshold(S, kappa)
            A = S >= theta
            np.fill_diagonal(A, False)
            sg = SimilarityGraph(S, A, theta, med, mad, kappa)
            groups = find_dense_groups(sg, min_group_size(len(g["client_ids"]), load_config(ROOT / "config/default.yaml").coordination), theta_rho).groups
            names = [{g["client_ids"][i] for i in grp} for grp in groups]
            rounds_any_group += bool(groups)
            rounds_true_group += any(true_members and len(n & true_members) / len(n | true_members) >= 0.5 for n in names)
            edges.append(int(np.triu(A, 1).sum()))
        out[f"{kappa:g}"] = {"rounds_with_any_dense_group": rounds_any_group,
                             "rounds_with_true_group_matched": rounds_true_group, "mean_edges": float(np.mean(edges))}
    return out


def _true_edges(run_dir: Path, members: set[str]) -> dict:
    """Edges joining two members of the true group: summed over rounds and per-round maximum."""
    per = []
    for f in sorted((run_dir / "coordination/graphs").glob("round_*.json")):
        g = json.loads(f.read_text())
        per.append(sum(1 for e in g["edges"] if e["source"] in members and e["target"] in members))
    return {"sum_over_rounds": sum(per), "max_in_one_round": max(per) if per else 0,
            "possible_per_round": len(members) * (len(members) - 1) // 2}


def main():
    print(LABEL)
    seeds4 = [200, 201, 202, 203]
    base = cfg("clean", **{"calibration.seeds": seeds4})
    prepared = prepare(base, ROOT)
    tpath, _ = run_calibration(base, ROOT, prepared, "smoke")
    trel = str(tpath.relative_to(ROOT))
    ccfg = cfg("clean", **{"calibration.seeds": seeds4, "trust.calibration_file": trel,
                           "coordination.validation_seeds": [30, 31]})
    cpath, cdoc = run_coordination_calibration(ccfg, ROOT, prepared, "smoke")
    crel = str(cpath.relative_to(ROOT))
    print(f"trust calibration: {trel}\ncoordination calibration: {crel}")
    print(f"  theta_rho: selected {cdoc['density']['selected']} ; false-group rate {cdoc['density']['false_group_rate']}"
          f" over {cdoc['density']['rounds_evaluated']} honest rounds")
    per = cdoc["persistence"]
    print(f"  pi: selected {per['selected']:.4f} (source {per['selection_source']}, tie={per['tie']})")
    for src in ("real_validation", "synthetic_validation"):
        print(f"    {src}: " + json.dumps({k: {"candidate_group_rounds": v["candidate_group_rounds"],
                                                 "confusion": v["confusion"], "f1": round(v["f1"], 4),
                                                 "false_coord": round(v["false_coordination_rate"], 4)}
                                             for k, v in per[src]["per_candidate"].items()}))
    print("    true synthetic candidates failing each condition: "
          + json.dumps(per["synthetic_validation"]["true_candidates_failing_each_condition"]))
    summary = {"label": LABEL, "trust_calibration": trel, "coordination_calibration": crel,
               "coordination_calibration_doc": {k: v for k, v in cdoc.items() if k != "persistence"} |
               {"persistence": {k: v for k, v in cdoc["persistence"].items()
                                   if k not in ("real_validation", "synthetic_validation")}}, "runs": []}
    for sc in SCENARIOS:
        runner, res = run_m6(cfg(sc, **{"trust.calibration_file": trel, "coordination.calibration_file": crel}),
                             ROOT, prepared)
        ev = json.loads((runner.run_dir / "coordination_eval.json").read_text())
        doc = json.loads((runner.run_dir / "coordination/M6.json").read_text())
        rounds = doc["rounds"]
        examples = [{"round": r["round"], "similarity_threshold": r["similarity_threshold"], "n_edges": r["n_edges"],
                     "groups": r["groups"]} for r in rounds if r["groups"]][:3]
        true = set(ev["true_groups"][0]) if ev["true_groups"] else set()
        diag = kappa_diagnostic(runner.run_dir, cdoc["density"]["selected"], true, [1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
        row = {"scenario": sc, "run_id": res.run_id, "coordination_dir": str((runner.run_dir / "coordination").relative_to(ROOT)),
               "theta_sim_range": [min(r["similarity_threshold"] for r in rounds), max(r["similarity_threshold"] for r in rounds)],
               "edge_rounds_total": sum(r["n_edges"] for r in rounds),        # edges summed over all rounds
               "edges_max_in_one_round": max(r["n_edges"] for r in rounds),
               "true_group_edge_rounds": _true_edges(runner.run_dir, set(ev["true_groups"][0]) if ev["true_groups"] else set()),
               "candidate_components": ev["candidate_components"], "dense_groups": ev["dense_groups"],
               "coordinated_groups": ev["coordinated_groups_flagged"], "group_precision": ev["group_precision"],
               "group_recall": ev["group_recall"], "honest_false_coordination_rate": ev["honest_false_coordination_rate"],
               "m6_exclusion_vs_identity": ev["m6_exclusion_vs_identity"]["confusion"],
               "theta_sim_stats": {"min": float(np.min([r["similarity_threshold"] for r in rounds])),
                                   "median": float(np.median([r["similarity_threshold"] for r in rounds])),
                                   "max": float(np.max([r["similarity_threshold"] for r in rounds]))},
               "exclusion_attribution": ev["exclusion_attribution"], "indicator_rates": ev["indicator_rates"],
               "true_groups": ev["true_groups"], "examples": examples, "kappa_diagnostic": diag}
        summary["runs"].append(row)
        print(f"{sc:14s} {res.run_id}  theta_sim {row['theta_sim_range'][0]:.3f}..{row['theta_sim_range'][1]:.3f}  "
              f"edge-rounds {row['edge_rounds_total']} (max/round {row['edges_max_in_one_round']})  candidates {row['candidate_components']}  dense {row['dense_groups']}  "
              f"coordinated {row['coordinated_groups']}  attribution {json.dumps(row['exclusion_attribution'])}")
    tmp = ROOT / "results/_repro_p3"
    hashes = []
    for _ in range(2):
        shutil.rmtree(tmp, ignore_errors=True)
        runner, _ = run_m6(cfg("C_coordinated", **{"trust.calibration_file": trel, "coordination.calibration_file": crel,
                                                    "run.output_dir": str(tmp)}), ROOT, prepared)
        hashes.append(digest(runner.run_dir))
    shutil.rmtree(tmp)
    same = hashes[0] == hashes[1]
    print(f"reproducibility: {len(hashes[0])} files compared "
          f"(incl. {sum(k.startswith('coordination/') for k in hashes[0])} coordination files), identical={same}")
    summary["reproducibility"] = {"files_compared": len(hashes[0]), "identical": same}
    (ROOT / "results/p3").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/p3/verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
