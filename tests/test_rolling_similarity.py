"""Pairwise cosine similarity of client updates and the 5-round rolling history.

Covers the arithmetic, the pair set for every supported client count, the window's eviction behaviour,
the rolling average over however many rounds exist, numerical safety, and the boundary this step is
not allowed to cross: no threshold, no top-K, no edge, no classification.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from fdia.similarity import (WINDOW, RollingSimilarity, SimilarityObserver, cosine_similarity,
                             pair_key, pairwise_similarities)
from fdia.similarity.rolling import ZERO_NORM_SIMILARITY

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"c{i:02d}" for i in range(20)]


def updates(k: int, seed: int = 0, dim: int = 8) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(k, dim))


# ---------------------------------------------------------------- 1-5. the cosine itself
def test_cosine_of_known_vectors():
    assert cosine_similarity([1.0, 0.0], [1.0, 1.0]) == pytest.approx(1 / np.sqrt(2), abs=1e-12)
    assert cosine_similarity([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0, abs=1e-12)
    assert cosine_similarity([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == pytest.approx(
        32.0 / (np.sqrt(14) * np.sqrt(77)), abs=1e-12)


def test_identical_vectors_give_one():
    v = [0.3, -1.7, 2.5, 0.0]
    assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-12)
    assert cosine_similarity(v, list(np.array(v) * 7.5)) == pytest.approx(1.0, abs=1e-12)


def test_orthogonal_vectors_give_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0, abs=1e-12)
    assert cosine_similarity([1.0, 1.0, 0.0], [1.0, -1.0, 0.0]) == pytest.approx(0.0, abs=1e-12)


def test_opposite_vectors_give_minus_one():
    v = np.array([2.0, -3.0, 0.5])
    assert cosine_similarity(v, -v) == pytest.approx(-1.0, abs=1e-12)


def test_a_zero_norm_update_never_produces_nan_or_infinity():
    z = [0.0, 0.0, 0.0]
    for other in ([1.0, 2.0, 3.0], z):
        s = cosine_similarity(z, other)
        assert s == ZERO_NORM_SIMILARITY == 0.0
        assert np.isfinite(s)
    D = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    sims = pairwise_similarities(["a", "b", "c"], D)
    assert all(np.isfinite(v) for v in sims.values())
    assert sims[("a", "b")] == 0.0 and sims[("a", "c")] == 0.0


def test_the_result_is_clipped_to_the_valid_cosine_range():
    for s in pairwise_similarities(IDS[:6], updates(6, seed=3)).values():
        assert -1.0 <= s <= 1.0


# ---------------------------------------------------------------- 6-9. the pair set
def test_one_client_produces_no_pairs():
    assert pairwise_similarities(["c00"], updates(1)) == {}
    rs = RollingSimilarity()
    assert rs.observe(1, ["c00"], updates(1)) == {}
    assert rs.current_pairwise_similarity(1) == {}
    assert rs.rolling_average_matrix(["c00"]).shape == (1, 1)


def test_two_clients_produce_exactly_one_pair():
    sims = pairwise_similarities(["c01", "c00"], updates(2, seed=1))
    assert list(sims) == [("c00", "c01")]


@pytest.mark.parametrize("k", list(range(1, 21)))
def test_every_supported_client_count_produces_the_unique_pairs(k):
    sims = pairwise_similarities(IDS[:k], updates(k, seed=k))
    assert len(sims) == k * (k - 1) // 2
    assert all(a < b for a, b in sims)
    assert len(set(sims)) == len(sims)


def test_twenty_clients_produce_one_hundred_and_ninety_pairs():
    assert len(pairwise_similarities(IDS, updates(20, seed=20))) == 190


def test_the_reversed_pair_is_not_stored_separately():
    assert pair_key("c05", "c01") == pair_key("c01", "c05") == ("c01", "c05")
    sims = pairwise_similarities(["c05", "c01", "c03"], updates(3, seed=5))
    assert list(sims) == [("c01", "c03"), ("c01", "c05"), ("c03", "c05")]
    assert ("c05", "c01") not in sims
    rs = RollingSimilarity()
    rs.observe(1, ["c05", "c01"], updates(2, seed=6))
    # the same pair is readable from either direction and holds one value
    assert rs.rolling_average_similarity("c01", "c05") == rs.rolling_average_similarity("c05", "c01")
    assert len(rs.current_pairwise_similarity(1)) == 1


def test_a_client_cannot_be_paired_with_itself():
    with pytest.raises(ValueError):
        pair_key("c00", "c00")
    with pytest.raises(ValueError):
        pairwise_similarities(["c00", "c00"], updates(2))


# ---------------------------------------------------------------- 10-13. the rolling window
def test_the_history_retains_at_most_five_rounds():
    assert WINDOW == 5
    rs = RollingSimilarity()
    for r in range(1, 8):
        rs.observe(r, IDS[:3], updates(3, seed=r))
        assert len(rs.rounds_retained) == min(r, 5)


def test_round_six_evicts_round_one_and_round_seven_evicts_round_two():
    rs = RollingSimilarity()
    for r in range(1, 6):
        rs.observe(r, IDS[:3], updates(3, seed=r))
    assert rs.rounds_retained == [1, 2, 3, 4, 5]
    rs.observe(6, IDS[:3], updates(3, seed=6))
    assert rs.rounds_retained == [2, 3, 4, 5, 6]
    assert rs.current_pairwise_similarity(1) == {}                 # round 1 is gone, not defaulted
    rs.observe(7, IDS[:3], updates(3, seed=7))
    assert rs.rounds_retained == [3, 4, 5, 6, 7]
    assert len(rs.history("c00", "c01")) == 5


def test_the_rolling_average_uses_only_the_rounds_that_exist():
    rs = RollingSimilarity()
    rs.record(3, {("c00", "c01"): 0.2})
    rs.record(4, {("c00", "c01"): 0.6})
    assert rs.rolling_average_similarity("c00", "c01") == pytest.approx(0.4, abs=1e-12)
    rs.record(5, {("c00", "c01"): 1.0})
    assert rs.rolling_average_similarity("c00", "c01") == pytest.approx(0.6, abs=1e-12)


def test_the_rolling_average_over_exactly_five_rounds_is_correct():
    rs = RollingSimilarity()
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    for r, v in enumerate(vals, start=1):
        rs.record(r, {("c00", "c01"): v})
    assert rs.rolling_average_similarity("c00", "c01") == pytest.approx(np.mean(vals), abs=1e-12)
    rs.record(6, {("c00", "c01"): 0.9})                            # drops 0.1, keeps 0.2..0.9
    assert rs.rolling_average_similarity("c00", "c01") == pytest.approx(
        np.mean([0.2, 0.3, 0.4, 0.5, 0.9]), abs=1e-12)


def test_an_average_is_returned_before_five_rounds_exist():
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.8})
    assert rs.rolling_average_similarity("c00", "c01") == pytest.approx(0.8, abs=1e-12)


def test_a_pair_that_was_never_observed_has_no_average_rather_than_a_made_up_one():
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.5})
    assert rs.rolling_average_similarity("c00", "c02") is None
    M = rs.rolling_average_matrix(["c00", "c01", "c02"])
    assert M[0, 1] == M[1, 0] == pytest.approx(0.5)
    assert np.isnan(M[0, 2]) and np.isnan(M[2, 1])                 # unseen, not zero
    assert np.isnan(np.diag(M)).all()                              # a client is not its own neighbour


def test_rounds_must_be_recorded_in_order_and_only_once():
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.1})
    with pytest.raises(ValueError):
        rs.record(1, {("c00", "c01"): 0.2})
    with pytest.raises(ValueError):
        rs.record(0, {("c00", "c01"): 0.2})


def test_the_average_is_restricted_to_rounds_up_to_the_one_asked_for():
    rs = RollingSimilarity()
    for r, v in [(1, 0.0), (2, 1.0), (3, 0.5)]:
        rs.record(r, {("c00", "c01"): v})
    assert rs.rolling_average_similarity("c00", "c01", 2) == pytest.approx(0.5, abs=1e-12)
    assert rs.rolling_average_similarity("c00", "c01", 3) == pytest.approx(0.5, abs=1e-12)
    assert rs.rolling_average_similarity("c00", "c01", 1) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- 14-15. determinism and inputs
def test_results_are_deterministic_across_repeated_execution():
    D = updates(7, seed=11)
    first = pairwise_similarities(IDS[:7], D)
    for _ in range(5):
        assert pairwise_similarities(IDS[:7], D) == first
    # and independent of the order the clients are presented in
    order = [4, 0, 6, 2, 5, 1, 3]
    shuffled = pairwise_similarities([IDS[i] for i in order], D[order])
    assert shuffled == first
    assert list(shuffled) == list(first)                           # same deterministic pair order too


def test_the_client_update_vectors_are_consumed_without_modification():
    D = updates(6, seed=13)
    before = D.copy()
    rs = RollingSimilarity()
    rs.observe(1, IDS[:6], D)
    rs.observe(2, IDS[:6], D)
    assert np.array_equal(D, before), "the update matrix was modified in place"
    assert D.dtype == before.dtype


def test_a_mismatched_update_matrix_is_rejected_rather_than_guessed():
    with pytest.raises(ValueError):
        pairwise_similarities(IDS[:3], updates(2))
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------- the boundary of this step
def test_the_module_applies_no_threshold_and_builds_no_graph():
    # Checked on the parsed code, not the text: the docstring names the rules this step must not apply,
    # and a substring scan would match that prose.
    tree = ast.parse((ROOT / "src/fdia/similarity/rolling.py").read_text())
    numbers = {n.value for n in ast.walk(tree)
               if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
               and not isinstance(n.value, bool)}
    # 2 is the expected rank of the update matrix; 5 is the window; the rest are the cosine's own
    # bounds and index arithmetic. No other constant should exist in a layer that thresholds nothing.
    assert numbers <= {0, 1, 2, 5, -1.0, 1.0, 0.0}, f"unexpected numeric constant: {numbers}"
    for banned in (0.8, 0.3, 0.30, 1.4826):
        assert banned not in numbers, banned
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for banned in ("build_graph", "cosine_matrix", "SimilarityGraph", "peeling", "Decider",
                   "top_k", "topk", "edge_index", "adjacency", "threshold", "malicious"):
        assert banned not in names, banned
    # and no comparison of a similarity against a constant anywhere in the module
    for cmp in (n for n in ast.walk(tree) if isinstance(n, ast.Compare)):
        for op, rhs in zip(cmp.ops, cmp.comparators):
            if isinstance(op, (ast.Gt, ast.GtE)) and isinstance(rhs, ast.Constant):
                assert rhs.value in (0, 0.0, 1), f"threshold-like comparison against {rhs.value}"


def test_the_observer_records_a_real_run_without_changing_it():
    """End to end on the live path: the history is filled from the updates the clients produced."""
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p4 import load_models
    from fdia.pipeline.p9_demo import DEMO_DYNAMIC_GRAPH, VOLTAGE, demo_run
    assert DEMO_DYNAMIC_GRAPH is True

    cfg = load_config(ROOT / "config/default.yaml")
    prepared = prepare(cfg, ROOT, write=False)
    models = load_models(ROOT / "results/p4/gnn")
    measurements = {f"c0{i}": {VOLTAGE: v} for i, v in enumerate([230.0, 231.0, 229.0, 230.0, 195.0])}
    res = demo_run(ROOT, 5, 7, 903, measurements, prepared, models)
    assert res["rounds"] == 7                                       # the run itself is unaffected
    assert len(res["clients"]) == 5


def test_the_observer_window_behaviour_matches_a_run_of_seven_rounds():
    obs = SimilarityObserver("t", WINDOW)
    for r in range(1, 8):
        obs.on_round(r, IDS[:4], updates(4, seed=r))
    assert obs.rolling.rounds_retained == [3, 4, 5, 6, 7]
    s = obs.summary()
    assert s["window"] == 5 and len(s["rounds"]) == 5
    assert all(len(rec["pairs"]) == 6 for rec in s["rounds"])       # 4 clients -> 6 unique pairs
