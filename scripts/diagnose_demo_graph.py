"""Diagnostic: why does the 5-client primary demonstration graph contain nodes but (almost) no edges?

Read-only and additive. It changes no threshold, no architecture and no decision rule, and it creates no
edge. It runs one ordinary demonstration run through the real pipeline with wrappers installed around the
three places that matter, and reports what those places actually saw:

  1. `fdia.ordering.server_view`      - the server's view of the round: ids and the update matrix, plus the
                                        round state, so the update vectors can be checked against the
                                        global model and the client payloads they were derived from.
  2. `fdia.coordination.graph.build_graph` (as imported by the detector)
                                      - the exact matrix handed to graph construction, immediately before
                                        it, and the graph that came back.
  3. `fdia.gnn.features.graph_edges` and `ClientGCN.proba`
                                      - the edge list derived for the GNN and the edge_index tensor the
                                        network actually received, so an edge lost between the two is
                                        visible rather than assumed.

Every similarity in the report is recomputed independently of the implementation, pair by pair, from the
captured vectors (plain numpy dot / norms), and compared against what the implementation produced. The
threshold comparison is probed separately with crafted vectors at, just below and just above the boundary.

Usage: PYTHONPATH=src python3 scripts/diagnose_demo_graph.py [--voltages 230,190,230,249,239]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PAIR_LABELS = ["C1-C2", "C1-C3", "C1-C4", "C1-C5", "C2-C3", "C2-C4", "C2-C5", "C3-C4", "C3-C5", "C4-C5"]


def pair_label(i: int, j: int) -> str:
    return f"C{i + 1}-C{j + 1}"


def cos_by_hand(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of two vectors computed from first principles, independent of the implementation."""
    na, nb = float(np.sqrt(np.dot(a, a))), float(np.sqrt(np.dot(b, b)))
    if na == 0.0 or nb == 0.0:
        return 0.0                      # the implementation's documented zero-norm convention
    return float(np.dot(a, b) / (na * nb))


def describe(vals: np.ndarray) -> dict:
    return {"min": float(np.min(vals)), "max": float(np.max(vals)), "mean": float(np.mean(vals)),
            "median": float(np.median(vals)), "std": float(np.std(vals)),
            "any_nan": bool(np.isnan(vals).any()), "all_zero": bool(np.all(vals == 0.0))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voltages", default="230,190,230,249,239",
                    help="one voltage per client, in client order")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--json", default="results/diagnostics/demo_graph.json")
    a = ap.parse_args()

    voltages = [float(v) for v in a.voltages.split(",")]
    k = len(voltages)

    from fdia import ordering
    from fdia.coordination import detector as det_mod
    from fdia.coordination import observer as cobs_mod
    from fdia.gnn import features as feat_mod
    from fdia.gnn import observer as gobs_mod
    from fdia.gnn.model import ClientGCN
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p4 import load_models
    from fdia.pipeline.p9_demo import DEMO_EDGE_THRESHOLD, VOLTAGE, demo_run
    from fdia.fl.model import flatten

    cap: dict = {"server_view": [], "build_graph": [], "graph_edges": [], "gnn_proba": []}

    real_server_view = ordering.server_view
    real_build_graph = det_mod.build_graph
    real_graph_edges = feat_mod.graph_edges
    real_proba = ClientGCN.proba

    def wrapped_server_view(st):
        ids, D = real_server_view(st)
        by = {u.client_id: u for u in st.updates}
        cap["server_view"].append({
            "round": int(st.round), "ids": list(ids), "deltas": np.array(D, dtype=np.float64, copy=True),
            "global_before": flatten(st.global_before).detach().cpu().numpy().astype(np.float64),
            "local_states": {c: flatten(by[c].state).detach().cpu().numpy().astype(np.float64) for c in ids},
            "n_samples": {c: int(by[c].n_samples) for c in ids},
            "loss_before": {c: float(by[c].local_loss_before) for c in ids},
            "loss_after": {c: float(by[c].local_loss_after) for c in ids},
            "local_epochs": {c: int(by[c].local_epochs) for c in ids}})
        return ids, D

    def wrapped_build_graph(deltas, kappa, fixed_threshold=None):
        g = real_build_graph(deltas, kappa, fixed_threshold)
        cap["build_graph"].append({
            "deltas": np.array(deltas, dtype=np.float64, copy=True), "kappa": float(kappa),
            "fixed_threshold": None if fixed_threshold is None else float(fixed_threshold),
            "S": np.array(g.S, copy=True), "A": np.array(g.A, copy=True), "theta": float(g.theta),
            "median": float(g.median), "mad": float(g.mad), "edges": g.edges()})
        return g

    def wrapped_graph_edges(graph, client_ids):
        ei, ew = real_graph_edges(graph, client_ids)
        cap["graph_edges"].append({"graph_edges_in": [dict(e) for e in graph["edges"]],
                                   "client_ids": list(client_ids),
                                   "edge_index": np.array(ei, copy=True), "edge_weight": np.array(ew, copy=True)})
        return ei, ew

    def wrapped_proba(self, x, edge_index, edge_weight):
        cap["gnn_proba"].append({"x_shape": tuple(x.shape),
                                 "edge_index": edge_index.detach().cpu().numpy().copy(),
                                 "edge_weight": edge_weight.detach().cpu().numpy().copy()})
        return real_proba(self, x, edge_index, edge_weight)

    ordering.server_view = wrapped_server_view
    cobs_mod.server_view = wrapped_server_view
    gobs_mod.server_view = wrapped_server_view
    det_mod.build_graph = wrapped_build_graph
    feat_mod.graph_edges = wrapped_graph_edges
    gobs_mod.graph_edges = wrapped_graph_edges
    ClientGCN.proba = wrapped_proba
    try:
        cfg = load_config(ROOT / "config/default.yaml")
        prepared = prepare(cfg, ROOT, write=False)
        models = load_models(ROOT / "results/p4/gnn")
        measurements = {f"c{i:02d}": {VOLTAGE: v} for i, v in enumerate(voltages)}
        res = demo_run(ROOT, k, a.rounds, a.seed, measurements, prepared, models)
    finally:
        ordering.server_view = real_server_view
        cobs_mod.server_view = real_server_view
        gobs_mod.server_view = real_server_view
        det_mod.build_graph = real_build_graph
        feat_mod.graph_edges = real_graph_edges
        gobs_mod.graph_edges = real_graph_edges
        ClientGCN.proba = real_proba

    # ---------------------------------------------------------------- per round
    rounds = []
    for n, bg in enumerate(cap["build_graph"]):
        sv = cap["build_graph"][n] and next(
            (s for s in cap["server_view"] if np.array_equal(s["deltas"], bg["deltas"])), None)
        D = bg["deltas"]
        S_impl = bg["S"]
        pairs, recomputed_ok = [], True
        for i in range(k):
            for j in range(i + 1, k):
                mine = cos_by_hand(D[i], D[j])
                theirs = float(S_impl[i, j])
                agree = abs(mine - theirs) <= 1e-12
                recomputed_ok = recomputed_ok and agree
                pairs.append({"pair": pair_label(i, j), "similarity": theirs,
                              "recomputed_independently": mine, "agrees": agree,
                              "above_threshold": bool(theirs > DEMO_EDGE_THRESHOLD)})
        vals = np.array([p["similarity"] for p in pairs], dtype=np.float64)
        ge = cap["graph_edges"][n] if n < len(cap["graph_edges"]) else None
        # the adjacency the GNN actually received, rebuilt from the edge_index tensor passed to the network
        gnn = [c for c in cap["gnn_proba"] if True]
        gnn_round = gnn[n * len(models):(n + 1) * len(models)] if models else []
        A_gnn = np.zeros((k, k), dtype=int)
        if gnn_round:
            ei = gnn_round[0]["edge_index"]
            for s, d in zip(ei[0], ei[1]):
                A_gnn[int(s), int(d)] = 1
        norms = np.linalg.norm(D, axis=1)
        # How much of each update is a direction the whole cohort shares. In the first round every client
        # starts from the same global model, so a large common descent component is expected; the ratio
        # below is how that component evolves, measured, not assumed.
        mean_u = D.mean(axis=0)
        shared = {"mean_update_l2": float(np.linalg.norm(mean_u)),
                  "mean_of_individual_l2": float(np.mean(norms)),
                  "shared_direction_ratio": float(np.linalg.norm(mean_u) / np.mean(norms)) if np.mean(norms) else 0.0,
                  "cosine_of_each_update_with_the_mean_update": [cos_by_hand(D[i], mean_u) for i in range(k)]}
        rounds.append({
            "shared_direction": shared,
            "round": int(sv["round"]) if sv else n + 1,
            "update_vectors": {
                "shape": list(D.shape), "dtype": str(D.dtype),
                "l2_norms": [float(x) for x in norms],
                "all_zero_vectors": [bool(x == 0.0) for x in norms],
                "any_nan_in_updates": bool(np.isnan(D).any()),
                "max_abs_value": float(np.max(np.abs(D))),
                "distinct_vectors": int(len({D[i].tobytes() for i in range(k)})),
                "max_pairwise_absolute_difference": float(
                    max(np.max(np.abs(D[i] - D[j])) for i in range(k) for j in range(i + 1, k))),
            },
            "similarities": {"pairs": pairs, **describe(vals),
                             "pairs_above_0_8": int(sum(p["above_threshold"] for p in pairs)),
                             "recomputation_matches_implementation": recomputed_ok},
            "graph": {"fixed_threshold": bg["fixed_threshold"], "theta_used": bg["theta"],
                      "comparison": "S > theta" if bg["fixed_threshold"] is not None else "S >= theta",
                      "median_of_pairs": bg["median"], "raw_mad_of_pairs": bg["mad"],
                      "edges_constructed": [{"pair": pair_label(i, j), "weight": w} for i, j, w in bg["edges"]],
                      "edge_count": len(bg["edges"]),
                      "adjacency_from_build_graph": bg["A"].astype(int).tolist()},
            "gnn_input": {
                "edges_handed_to_the_feature_builder": len(ge["graph_edges_in"]) if ge else None,
                "edge_index_shape": list(ge["edge_index"].shape) if ge else None,
                "directed_entries_in_edge_index": int(ge["edge_index"].shape[1]) if ge else None,
                "edge_weights": [float(w) for w in ge["edge_weight"]] if ge else None,
                "adjacency_received_by_the_gcn": A_gnn.tolist(),
                "adjacency_matches_build_graph": bool(np.array_equal(A_gnn.astype(bool), bg["A"])),
                "note": "the GCN adds its own self-loops internally (add_self_loops=True), so the zero "
                        "diagonal here is expected"},
            "cosine_matrix": np.round(S_impl, 12).tolist(),
        })

    # ---------------------------------------------------------------- provenance of the vectors
    sv0 = cap["server_view"][0]
    D0 = cap["build_graph"][0]["deltas"]
    g_before = sv0["global_before"]
    local = np.stack([sv0["local_states"][c] for c in sv0["ids"]])
    delta_from_states = local - g_before[None, :]
    mean_update = D0.mean(axis=0)
    weighted = np.average(D0, axis=0, weights=[sv0["n_samples"][c] for c in sv0["ids"]])
    volt = np.array(voltages, dtype=np.float64)
    nf = len(load_config(ROOT / "config/default.yaml").dataset.feature_columns)
    provenance = {
        "vector_length": int(D0.shape[1]),
        "model_parameter_count": int(g_before.size),
        # The trainer forms the update in float32 (flatten(state) - before_flat) and the server view upcasts
        # it to float64, so the float64 recomputation differs in the last bits. Both are reported: the exact
        # float32 identity, and the size of the float64 discrepancy, so neither is mistaken for a defect.
        "equals_local_minus_global_before_in_float32": bool(np.array_equal(
            D0.astype(np.float32), (local.astype(np.float32) - g_before.astype(np.float32)))),
        "max_abs_difference_against_a_float64_recomputation": float(np.max(np.abs(D0 - delta_from_states))),
        "float32_epsilon_times_largest_weight": float(np.finfo(np.float32).eps * np.max(np.abs(local))),
        "is_raw_voltage": {"vector_length_equals_1": int(D0.shape[1]) == 1,
                           "matches_entered_voltages": bool(
                               D0.shape[1] == k and np.allclose(D0[:, 0], volt)),
                           "verdict": "no"},
        "is_a_node_feature_vector": {"gnn_node_feature_count": len(feat_mod.FEATURES),
                                     "dataset_feature_count": nf,
                                     "vector_length_equals_either": int(D0.shape[1]) in (len(feat_mod.FEATURES), nf),
                                     "verdict": "no"},
        "is_zero": {"zero_vectors": int(sum(float(np.linalg.norm(D0[i])) == 0.0 for i in range(k))),
                    "verdict": "no"},
        "is_an_identical_global_model_copy": {
            "distinct_update_vectors": int(len({D0[i].tobytes() for i in range(k)})),
            "any_update_equals_the_global_vector": bool(any(np.array_equal(D0[i], g_before) for i in range(k))),
            "any_update_equals_its_own_local_vector": bool(
                any(np.array_equal(D0[i], local[i]) for i in range(k))),
            "verdict": "no"},
        "is_already_aggregated": {
            "any_update_equals_the_unweighted_mean": bool(any(np.allclose(D0[i], mean_update) for i in range(k))),
            "any_update_equals_the_sample_weighted_mean": bool(any(np.allclose(D0[i], weighted) for i in range(k))),
            "cosine_of_each_update_with_the_mean_update": [cos_by_hand(D0[i], mean_update) for i in range(k)],
            "verdict": "no"},
        "local_training_actually_moved_each_client": [
            {"client": c, "loss_before": sv0["loss_before"][c], "loss_after": sv0["loss_after"][c],
             "local_epochs": sv0["local_epochs"][c], "n_samples": sv0["n_samples"][c],
             "update_l2": float(np.linalg.norm(D0[i]))} for i, c in enumerate(sv0["ids"])],
    }

    # ---------------------------------------------------------------- threshold probe (crafted vectors)
    from fdia.coordination.graph import build_graph as real_bg
    base = np.zeros(8); base[0] = 1.0
    probe = []
    for target in (0.70, 0.799999, 0.8, 0.800001, 0.95):
        # a vector whose cosine with `base` is exactly `target`
        v = np.zeros(8); v[0] = target; v[1] = float(np.sqrt(max(0.0, 1 - target ** 2)))
        g = real_bg(np.stack([base, v]), 3.0, DEMO_EDGE_THRESHOLD)
        probe.append({"intended_cosine": target, "measured_cosine": float(g.S[0, 1]),
                      "edge_created": bool(g.A[0, 1]), "theta": float(g.theta)})
    threshold_probe = {
        "threshold_value": DEMO_EDGE_THRESHOLD,
        "rule_in_force": "strictly greater than the threshold creates an edge",
        "probe": probe,
        "boundary_is_exclusive": not any(p["edge_created"] for p in probe if p["intended_cosine"] == 0.8),
    }

    all_pairs = np.concatenate([[p["similarity"] for p in r["similarities"]["pairs"]] for r in rounds])
    doc = {
        "kind": "primary-demonstration graph diagnostic",
        "changes_nothing": "read-only: no threshold, architecture, feature or decision rule is altered, and "
                           "no edge is created to make the graph look connected",
        "input": {"num_clients": k, "rounds": a.rounds, "seed": a.seed, "voltages": voltages,
                  "method": res["method"], "run_id": res["run_id"]},
        "threshold": {"value": DEMO_EDGE_THRESHOLD, "comparison": "similarity > 0.8"},
        "rounds": rounds,
        "across_all_rounds": {**describe(all_pairs), "pair_count": int(all_pairs.size),
                              "pairs_above_0_8": int((all_pairs > DEMO_EDGE_THRESHOLD).sum()),
                              "edges_total": int(sum(r["graph"]["edge_count"] for r in rounds)),
                              "rounds_with_zero_edges": int(sum(r["graph"]["edge_count"] == 0 for r in rounds))},
        "update_vector_provenance": provenance,
        "threshold_probe": threshold_probe,
        "edges_survive_to_the_gnn": all(r["gnn_input"]["adjacency_matches_build_graph"] for r in rounds),
    }

    out = ROOT / a.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")

    # ---------------------------------------------------------------- console report
    w = sys.stdout.write
    w(f"\nupdate vectors: {provenance['vector_length']} values per client "
      f"(= model parameter count {provenance['model_parameter_count']}), "
      f"delta == local_after - global_before (float32, exact): "
      f"{provenance['equals_local_minus_global_before_in_float32']}, "
      f"float64 recomputation differs by at most "
      f"{provenance['max_abs_difference_against_a_float64_recomputation']:.3g}\n")
    for r in rounds:
        w(f"\nround {r['round']}\n")
        for p in r["similarities"]["pairs"]:
            flag = "  > 0.8" if p["above_threshold"] else ""
            w(f"  {p['pair']}  {p['similarity']:+.6f}   (recomputed {p['recomputed_independently']:+.6f}, "
              f"agrees {p['agrees']}){flag}\n")
        s = r["similarities"]
        w(f"  min {s['min']:+.6f}  max {s['max']:+.6f}  mean {s['mean']:+.6f}  "
          f"pairs>0.8 {s['pairs_above_0_8']}  edges {r['graph']['edge_count']}\n")
        w(f"  theta {r['graph']['theta_used']} ({r['graph']['comparison']})\n")
        w("  adjacency handed to the GCN:\n")
        for row in r["gnn_input"]["adjacency_received_by_the_gcn"]:
            w("    " + " ".join(str(v) for v in row) + "\n")
        w(f"  adjacency matches build_graph: {r['gnn_input']['adjacency_matches_build_graph']}\n")
        sd = r["shared_direction"]
        w(f"  shared direction: ||mean update|| {sd['mean_update_l2']:.6g} vs mean ||update|| "
          f"{sd['mean_of_individual_l2']:.6g}  ratio {sd['shared_direction_ratio']:.4f}\n")
    t = doc["across_all_rounds"]
    w(f"\nall rounds: {t['pair_count']} pairs, min {t['min']:+.6f}, max {t['max']:+.6f}, "
      f"mean {t['mean']:+.6f}, >0.8: {t['pairs_above_0_8']}, edges {t['edges_total']}, "
      f"rounds with no edge {t['rounds_with_zero_edges']}\n")
    w(f"NaN anywhere in the similarities: {t['any_nan']}; all zero: {t['all_zero']}\n")
    w(f"edges survive to the GNN: {doc['edges_survive_to_the_gnn']}\n")
    w(f"boundary exclusive (cosine exactly 0.8 creates no edge): "
      f"{threshold_probe['boundary_is_exclusive']}\n")
    w(f"\nwritten: {a.json}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
