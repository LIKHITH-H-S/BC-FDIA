"""The dynamic client graph: rolling 5-round averages, 0.30 inclusive eligibility, per-source top-K.

Covers eligibility at and around the threshold, the top-K rule across every supported client count,
deterministic ordering and tie-breaking, the directed selection and its symmetric closure, rebuild per
round, and the boundary: no fixed 0.8, no median + 3*MAD, and no second cosine implementation.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from fdia.similarity import RollingSimilarity
from fdia.similarity.graph import (MIN_SIMILARITY, SIMILARITY_SOURCE, DynamicGraph, build_dynamic_graph,
                                   eligible, select_neighbours, top_k_for)

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"c{i:02d}" for i in range(20)]


def matrix(ids, pairs: dict[tuple[str, str], float]) -> np.ndarray:
    """A rolling-average matrix: NaN everywhere except the pairs given."""
    M = np.full((len(ids), len(ids)), np.nan)
    idx = {c: i for i, c in enumerate(ids)}
    for (a, b), v in pairs.items():
        M[idx[a], idx[b]] = M[idx[b], idx[a]] = v
    return M


def rolling_with(ids, pairs: dict[tuple[str, str], float], rounds: int = 1) -> RollingSimilarity:
    rs = RollingSimilarity()
    for r in range(1, rounds + 1):
        rs.record(r, {(min(a, b), max(a, b)): v for (a, b), v in pairs.items()})
    return rs


def graph_of(ids, pairs, rounds: int = 1) -> DynamicGraph:
    return build_dynamic_graph(ids, rolling_with(ids, pairs, rounds), rounds)


# ---------------------------------------------------------------- 1-4. eligibility
def test_exactly_the_threshold_is_eligible():
    assert MIN_SIMILARITY == 0.30
    assert eligible(0.30) is True
    assert eligible(0.3000000001) is True
    g = graph_of(IDS[:2], {("c00", "c01"): 0.30})
    assert len(g.undirected_edges()) == 1


def test_just_below_the_threshold_is_not_eligible():
    assert eligible(0.2999) is False
    assert graph_of(IDS[:2], {("c00", "c01"): 0.2999}).undirected_edges() == []


def test_a_negative_similarity_is_not_eligible():
    for v in (-0.01, -0.5, -1.0):
        assert eligible(v) is False
    # not rescaled and not absolute-valued: -0.9 stays ineligible
    assert graph_of(IDS[:2], {("c00", "c01"): -0.9}).undirected_edges() == []


def test_an_unseen_pair_is_not_eligible_and_is_never_read_as_zero():
    assert eligible(float("nan")) is False
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.9})                 # c02 never appears
    g = build_dynamic_graph(["c00", "c01", "c02"], rs, 1)
    assert np.isnan(g.weights[0, 2]) and np.isnan(g.weights[1, 2])
    assert [(g.client_ids[a], g.client_ids[b]) for a, b, _ in g.undirected_edges()] == [("c00", "c01")]
    assert g.degree().tolist() == [1, 1, 0]


# ---------------------------------------------------------------- 5-9. the top-K rule
@pytest.mark.parametrize("k,expected", [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (9, 4), (20, 4)])
def test_the_top_k_rule_is_min_four_and_k_minus_one(k, expected):
    assert top_k_for(k) == expected


def test_one_client_produces_no_edges_and_no_error():
    g = graph_of(["c00"], {})
    assert g.top_k == 0 and g.undirected_edges() == [] and g.directed_edges() == []
    assert g.density() == 0.0 and g.as_record()["edges"] == []


def test_two_clients_keep_at_most_one_neighbour_each():
    g = graph_of(IDS[:2], {("c00", "c01"): 0.75})
    assert g.top_k == 1
    assert all(len(v) <= 1 for v in g.selections().values())
    assert len(g.undirected_edges()) == 1


def test_three_clients_keep_at_most_two_neighbours_each():
    g = graph_of(IDS[:3], {("c00", "c01"): 0.9, ("c00", "c02"): 0.8, ("c01", "c02"): 0.7})
    assert g.top_k == 2
    assert all(len(v) <= 2 for v in g.selections().values())


@pytest.mark.parametrize("k", [5, 6, 10, 20])
def test_five_or_more_clients_keep_at_most_four_neighbours_each(k):
    ids = IDS[:k]
    pairs = {(ids[i], ids[j]): 0.5 + 0.001 * (i * k + j) for i in range(k) for j in range(i + 1, k)}
    g = graph_of(ids, pairs)
    assert g.top_k == 4
    sel = g.selections()
    assert all(len(v) == 4 for v in sel.values()), {c: len(v) for c, v in sel.items()}
    assert g.chosen.sum() == 4 * k                       # every client chose exactly four


@pytest.mark.parametrize("k", list(range(1, 21)))
def test_every_supported_client_count_builds_a_graph(k):
    ids = IDS[:k]
    pairs = {(ids[i], ids[j]): 0.9 for i in range(k) for j in range(i + 1, k)}
    g = graph_of(ids, pairs)
    assert g.top_k == top_k_for(k)
    assert all(len(v) <= g.top_k for v in g.selections().values())
    A = g.adjacency()
    assert np.array_equal(A, A.T) and not A.diagonal().any()


# ---------------------------------------------------------------- 10-13. selection behaviour
def test_top_k_keeps_the_highest_rolling_similarities():
    """The worked example from the specification."""
    ids = [f"c{i:02d}" for i in range(10)]
    pairs = {("c00", "c03"): 0.91, ("c00", "c07"): 0.84, ("c00", "c02"): 0.81,
             ("c00", "c05"): 0.76, ("c00", "c08"): 0.72}
    g = graph_of(ids, pairs)
    chosen = [t for t, _ in g.selections()["c00"]]
    assert chosen == ["c03", "c07", "c02", "c05"]        # c08, the fifth, is dropped
    assert [round(w, 2) for _, w in g.selections()["c00"]] == [0.91, 0.84, 0.81, 0.76]


def test_the_client_id_breaks_ties_deterministically():
    ids = IDS[:6]
    pairs = {("c00", c): 0.5 for c in ids[1:]}           # five neighbours, all identical
    g = graph_of(ids, pairs)
    assert [t for t, _ in g.selections()["c00"]] == ["c01", "c02", "c03", "c04"]
    # and the same whichever order the clients are presented in
    rs = rolling_with(ids, pairs)
    shuffled = build_dynamic_graph(list(reversed(ids)), rs, 1)
    assert sorted(t for t, _ in shuffled.selections()["c00"]) == ["c01", "c02", "c03", "c04"]


def test_fewer_eligible_neighbours_than_top_k_are_not_padded():
    ids = IDS[:6]
    g = graph_of(ids, {("c00", "c01"): 0.9, ("c00", "c02"): 0.4})
    assert g.top_k == 4
    assert len(g.selections()["c00"]) == 2               # only two eligible, so two
    assert g.selections()["c03"] == []                   # none eligible, so none
    assert len(g.undirected_edges()) == 2


def test_edge_weights_are_the_rolling_averages_themselves():
    ids = IDS[:3]
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.40, ("c00", "c02"): 0.20, ("c01", "c02"): 0.90})
    rs.record(2, {("c00", "c01"): 0.80, ("c00", "c02"): 0.60, ("c01", "c02"): 0.10})
    g = build_dynamic_graph(ids, rs, 2)
    weights = {(a, b): w for a, b, w in g.directed_edges()}
    assert weights[("c00", "c01")] == pytest.approx(0.60)    # mean(0.40, 0.80)
    assert weights[("c00", "c02")] == pytest.approx(0.40)    # mean(0.20, 0.60)
    assert weights[("c01", "c02")] == pytest.approx(0.50)    # mean(0.90, 0.10)
    for a, b, w in g.undirected_edges():
        assert w == pytest.approx(rs.rolling_average_similarity(g.client_ids[a], g.client_ids[b]))


# ---------------------------------------------------------------- 14. rebuilt every round
def test_the_graph_is_rebuilt_when_the_rolling_averages_change():
    ids = IDS[:3]
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.9, ("c00", "c02"): 0.1, ("c01", "c02"): 0.1})
    g1 = build_dynamic_graph(ids, rs, 1)
    rs.record(2, {("c00", "c01"): 0.1, ("c00", "c02"): 0.9, ("c01", "c02"): 0.9})
    g2 = build_dynamic_graph(ids, rs, 2)
    assert g1.round == 1 and g2.round == 2
    assert not np.array_equal(g1.adjacency(), g2.adjacency()), "the graph did not change with the history"
    assert g1.as_record()["edges"] != g2.as_record()["edges"]


def test_the_graph_uses_only_the_history_available_so_far():
    ids = IDS[:2]
    rs = RollingSimilarity()
    for r, v in enumerate([0.9, 0.9, 0.9, 0.9, 0.9, 0.0], start=1):
        rs.record(r, {("c00", "c01"): v})
        g = build_dynamic_graph(ids, rs, r)
        assert g.rounds_averaged == rs.rounds_retained
        if r <= 5:
            assert len(g.undirected_edges()) == 1
    assert len(build_dynamic_graph(ids, rs, 6).undirected_edges()) == 1   # mean(.9,.9,.9,.9,0) = 0.72


# ---------------------------------------------------------------- 15-17. the boundary
def test_the_module_uses_neither_old_threshold_rule_and_computes_no_cosine():
    tree = ast.parse((ROOT / "src/fdia/similarity/graph.py").read_text())
    numbers = {n.value for n in ast.walk(tree)
               if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
               and not isinstance(n.value, bool)}
    assert 0.8 not in numbers and 1.4826 not in numbers and 3 not in numbers
    assert numbers <= {0, 1, 2, 4, 0.0, 0.30}, numbers
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    # no second cosine: the graph reads the rolling layer's matrix and computes no similarity itself
    for banned in ("cosine_matrix", "cosine_similarity", "relative_threshold", "build_graph",
                   "median", "mad", "norm", "dot"):
        assert banned not in names, banned
    assert "rolling_average_matrix" in names


def test_the_live_demonstration_path_no_longer_applies_the_old_rules():
    demo = (ROOT / "src/fdia/pipeline/p9_demo.py").read_text()
    assert "DEMO_EDGE_THRESHOLD" not in demo and "fixed_similarity_threshold" not in demo
    from fdia.pipeline.p9_demo import DEMO_DYNAMIC_GRAPH
    assert DEMO_DYNAMIC_GRAPH is True


def test_the_detector_skips_both_old_rules_when_a_rolling_history_is_supplied():
    import inspect
    from fdia.coordination.detector import CoordinationDetector
    src = inspect.getsource(CoordinationDetector.observe)
    assert "build_dynamic_graph" in src and "build_graph(" in src          # both paths exist
    assert src.index("build_dynamic_graph") < src.index("else:")           # dynamic first, legacy in else
    assert "rolling" in inspect.signature(CoordinationDetector.__init__).parameters


# ---------------------------------------------------------------- 18-20. representation
def test_each_clients_selection_is_independent():
    """c00 choosing c03 does not make c03 choose c00."""
    ids = IDS[:6]
    pairs = {("c00", "c05"): 0.35}                        # c00's only eligible neighbour
    pairs.update({("c05", c): 0.95 for c in ids[1:5]})    # c05 has four better ones
    g = graph_of(ids, pairs)
    assert "c05" in [t for t, _ in g.selections()["c00"]]
    assert "c00" not in [t for t, _ in g.selections()["c05"]], "c05's own top-K was overridden"
    assert len(g.selections()["c05"]) == 4


def test_both_directions_are_emitted_for_the_gnn_with_the_selected_weight():
    ids = IDS[:6]
    pairs = {("c00", "c05"): 0.35}
    pairs.update({("c05", c): 0.95 for c in ids[1:5]})
    g = graph_of(ids, pairs)
    directed = {(a, b): w for a, b, w in g.directed_edges()}
    # the one-sided choice still produces a usable undirected edge for message passing
    assert directed[("c00", "c05")] == pytest.approx(0.35)
    assert directed[("c05", "c00")] == pytest.approx(0.35)
    assert len(g.directed_edges()) == 2 * len(g.undirected_edges())
    # and the record hands the GNN's edge builder one entry per pair, which it expands to both ways
    from fdia.gnn.features import graph_edges
    ei, ew = graph_edges(g.as_record(), ids)
    assert ei.shape[1] == 2 * len(g.as_record()["edges"]) == len(g.directed_edges())
    A = np.zeros((6, 6), bool)
    for s, d in zip(ei[0], ei[1]):
        A[int(s), int(d)] = True
    assert np.array_equal(A, g.adjacency())


def test_the_output_is_deterministic_across_repeated_runs():
    ids = IDS[:8]
    rng = np.random.default_rng(4)
    pairs = {(ids[i], ids[j]): float(rng.uniform(0.2, 0.9))
             for i in range(8) for j in range(i + 1, 8)}
    first = graph_of(ids, pairs).as_record()
    for _ in range(4):
        assert graph_of(ids, pairs).as_record() == first


def test_the_record_carries_the_semantics_the_specification_asks_for():
    g = graph_of(IDS[:5], {("c00", "c01"): 0.9, ("c02", "c03"): 0.5})
    rec = g.as_record()
    assert rec["similarity_source"] == SIMILARITY_SOURCE == "rolling_5_round"
    assert rec["min_similarity"] == rec["similarity_threshold"] == 0.30
    assert rec["top_k"] == 4 and rec["top_k_rule"] == "min(4, K - 1)"
    assert rec["edge_comparison"] == "rolling average >= threshold"
    assert rec["fixed_similarity_threshold"] is None
    assert rec["round"] == 1 and rec["rounds_averaged"] == [1]
    for e in rec["edges"]:
        assert set(e) == {"source", "target", "weight"}
    assert rec["selections"]["c00"] == [{"target": "c01", "weight": pytest.approx(0.9)}]
    # an unseen pair is reported as unknown, not as a similarity of zero
    assert rec["similarity_matrix"][0][4] is None


def test_the_selection_matrix_is_rejected_when_it_does_not_match_the_client_list():
    with pytest.raises(ValueError):
        select_neighbours(IDS[:3], np.zeros((2, 2)), 2)


# ---------------------------------------------------------------- end to end on the live path
def test_a_live_run_builds_a_dynamic_graph_every_round():
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p4 import load_models
    from fdia.pipeline.p9_demo import VOLTAGE, demo_run
    cfg = load_config(ROOT / "config/default.yaml")
    prepared = prepare(cfg, ROOT, write=False)
    models = load_models(ROOT / "results/p4/gnn")
    measurements = {f"c0{i}": {VOLTAGE: v} for i, v in enumerate([230.0, 231.0, 229.0, 230.0, 195.0])}
    res = demo_run(ROOT, 5, 7, 906, measurements, prepared, models)

    assert len(res["graph_rounds"]) == 7                       # rebuilt every round, not reused
    for gr in res["graph_rounds"]:
        assert gr["similarity_source"] == "rolling_5_round"
        assert gr["similarity_threshold"] == 0.30 and gr["top_k"] == 4
        assert gr["fixed_similarity_threshold"] is None
        for e in gr["edges"]:
            assert e["weight"] >= 0.30
        for picks in gr["selections"].values():
            assert len(picks) <= 4
    assert res["graph"]["rounds_averaged"] == [3, 4, 5, 6, 7]   # the window moved with the run
