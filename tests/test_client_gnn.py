"""The finalized architecture's client-level GNN: exactly three node features and a per-client P(malicious).

Pins the feature set, its order and its sources; the separation of labels from features; the fallback
for a client with no eligible relationship; and the refusal to load the earlier 12-feature checkpoint.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from fdia.gnn import client_features as CF
from fdia.gnn.client_features import FEATURES, NUM_FEATURES, node_features, recent_similarity, update_norms
from fdia.gnn.model import ClientGCN, build_gcn
from fdia.similarity import RollingSimilarity
from fdia.similarity.graph import build_dynamic_graph

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"c{i:02d}" for i in range(20)]


def rolling_all(ids, value=0.6, rounds=1) -> RollingSimilarity:
    rs = RollingSimilarity()
    pairs = {(ids[i], ids[j]): value for i in range(len(ids)) for j in range(i + 1, len(ids))}
    for r in range(1, rounds + 1):
        rs.record(r, pairs)
    return rs


def trust_records(ids, values=None):
    vals = values or {c: 0.5 for c in ids}
    return [{"client_id": c, "T": vals[c], "T_cur": vals[c], "T_mem": vals[c]} for c in ids]


def deltas(k, seed=0, dim=6):
    return np.random.default_rng(seed).normal(size=(k, dim))


# ---------------------------------------------------------------- 1-4. the feature matrix
def test_the_node_feature_matrix_has_exactly_three_columns():
    assert NUM_FEATURES == 3 and len(FEATURES) == 3
    ids = IDS[:5]
    X = node_features(ids, deltas(5), trust_records(ids), rolling_all(ids), 1)
    assert X.shape == (5, 3)


def test_the_feature_order_is_trust_then_update_norm_then_recent_similarity():
    assert FEATURES == ("trust", "update_norm", "recent_similarity")
    ids = ["c00", "c01"]
    D = np.array([[3.0, 4.0], [0.0, 1.0]])                    # norms 5 and 1
    rs = RollingSimilarity(); rs.record(1, {("c00", "c01"): 0.75})
    X = node_features(ids, D, trust_records(ids, {"c00": 0.9, "c01": 0.2}), rs, 1)
    assert X[0].tolist() == [0.9, 5.0, 0.75]
    assert X[1].tolist() == [0.2, 1.0, 0.75]


def test_no_old_feature_enters_the_active_matrix():
    old = ("T_cur", "T_mem", "z", "similarity", "trust_variance", "stability", "reliability",
           "update_norm_ratio", "coord_1", "coord_2", "coord_3", "coord_4")
    tree = ast.parse((ROOT / "src/fdia/gnn/client_features.py").read_text())
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for f in old:
        assert f not in names, f
        if f not in ("T_cur",):                               # read as a fallback key only, never a column
            assert f not in strings, f
    # the matrix itself is three columns wide and built in one place
    ids = IDS[:4]
    X = node_features(ids, deltas(4), trust_records(ids), rolling_all(ids), 1)
    assert X.shape[1] == 3


def test_labels_are_not_part_of_the_feature_matrix():
    src = (ROOT / "src/fdia/gnn/client_features.py").read_text()
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for banned in ("y", "label", "labels", "is_malicious", "attacker", "ground_truth", "plan", "active"):
        assert banned not in names, banned
    # no function here even accepts a label
    for fn in (node_features, recent_similarity, update_norms, CF.trust_values):
        params = set(inspect.signature(fn).parameters)
        assert not (params & {"y", "labels", "label", "plan", "ground_truth"}), fn.__name__


# ---------------------------------------------------------------- 5-8. where each feature comes from
def test_trust_is_the_step_one_voltage_trust_value():
    """The column is the trust record's own value, which on the live path is T = 1/(1+mean|V-230|)."""
    from fdia.trust.voltage import legacy_trust_record, voltage_trust
    t = voltage_trust([230.0, 234.0])                         # D = 2 -> T = 1/3
    rec = legacy_trust_record("c00", t, 2.0)
    ids = ["c00", "c01"]
    X = node_features(ids, deltas(2), [rec, legacy_trust_record("c01", 1.0, 0.0)], rolling_all(ids), 1)
    assert X[0, 0] == pytest.approx(1 / 3) and X[1, 0] == 1.0


def test_the_update_norm_is_the_l2_norm_of_the_canonical_update():
    D = np.array([[3.0, 4.0], [1.0, 1.0], [0.0, 0.0]])
    assert update_norms(D).tolist() == [5.0, pytest.approx(np.sqrt(2)), 0.0]
    ids = IDS[:3]
    X = node_features(ids, D, trust_records(ids), rolling_all(ids), 1)
    assert X[:, 1].tolist() == [5.0, pytest.approx(np.sqrt(2)), 0.0]


def test_the_similarity_feature_comes_from_the_rolling_layer():
    ids = ["c00", "c01", "c02"]
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.8, ("c00", "c02"): 0.2, ("c01", "c02"): 0.4})
    rs.record(2, {("c00", "c01"): 0.6, ("c00", "c02"): 0.2, ("c01", "c02"): 0.6})
    # rolling averages: c00-c01 0.70, c00-c02 0.20 (ineligible), c01-c02 0.50
    got = recent_similarity(ids, rs, 2)
    assert got[0] == pytest.approx(0.70)                      # only the eligible relationship counts
    assert got[1] == pytest.approx((0.70 + 0.50) / 2)
    assert got[2] == pytest.approx(0.50)


def test_no_cosine_is_recomputed_inside_the_feature_builder():
    tree = ast.parse((ROOT / "src/fdia/gnn/client_features.py").read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for banned in ("dot", "cosine_similarity", "cosine_matrix", "pairwise_similarities"):
        assert banned not in names, banned
    assert "rolling_average_similarity" in names               # it asks the rolling layer instead
    assert "norm" in names                                     # the update norm is its own feature


# ---------------------------------------------------------------- 9-11. edge cases and shape
def test_one_client_is_handled_without_nan_or_infinity():
    ids = ["c00"]
    rs = RollingSimilarity(); rs.record(1, {})
    X = node_features(ids, deltas(1), trust_records(ids), rs, 1)
    assert X.shape == (1, 3) and np.isfinite(X).all()
    assert X[0, 2] == CF.NO_RELATIONSHIP == 0.0


def test_a_client_with_no_eligible_relationship_takes_the_documented_fallback():
    ids = ["c00", "c01", "c02"]
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.9, ("c00", "c02"): 0.1, ("c01", "c02"): 0.1})
    got = recent_similarity(ids, rs, 1)
    assert got[2] == 0.0                                       # both of c02's pairs are below 0.30
    # unseen pairs are skipped rather than read as zero
    rs2 = RollingSimilarity(); rs2.record(1, {("c00", "c01"): 0.9})
    got2 = recent_similarity(ids, rs2, 1)
    assert got2[0] == pytest.approx(0.9) and got2[2] == 0.0
    # and the fallback does not put an edge into the graph
    g = build_dynamic_graph(ids, rs2, 1)
    assert g.degree().tolist() == [1, 1, 0]


@pytest.mark.parametrize("k", list(range(1, 21)))
def test_the_node_count_equals_the_client_count(k):
    ids = IDS[:k]
    rs = rolling_all(ids) if k > 1 else RollingSimilarity()
    if k == 1:
        rs.record(1, {})
    X = node_features(ids, deltas(k, seed=k), trust_records(ids), rs, 1)
    assert X.shape == (k, 3) and np.isfinite(X).all()


# ---------------------------------------------------------------- 12-13. the model output
@pytest.mark.parametrize("k", [1, 2, 3, 5, 12, 20])
def test_every_client_gets_one_probability_inside_the_unit_interval(k):
    ids = IDS[:k]
    rs = rolling_all(ids) if k > 1 else RollingSimilarity()
    if k == 1:
        rs.record(1, {})
    X = node_features(ids, deltas(k, seed=k), trust_records(ids), rs, 1)
    g = build_dynamic_graph(ids, rs, 1)
    from fdia.gnn.features import graph_edges
    ei, ew = graph_edges(g.as_record(), ids)
    model = build_gcn(0, in_features=NUM_FEATURES)
    p = model.proba(torch.tensor(X, dtype=torch.float32), torch.from_numpy(ei), torch.from_numpy(ew))
    assert p.shape == (k,)
    assert bool(((p >= 0.0) & (p <= 1.0)).all()) and bool(torch.isfinite(p).all())


def test_the_model_takes_three_input_features():
    m = build_gcn(0, in_features=NUM_FEATURES)
    assert m.conv1.in_channels == 3
    with pytest.raises(RuntimeError):
        m.proba(torch.zeros((4, 12)), torch.zeros((2, 0), dtype=torch.int64), torch.zeros(0))


# ---------------------------------------------------------------- 14. checkpoint compatibility
def test_the_old_twelve_feature_checkpoint_cannot_be_loaded_into_the_client_gnn():
    from fdia.pipeline.p16_gnn3 import load_model
    old = ROOT / "results/p4/gnn/M8"
    assert old.exists(), "the earlier model should still be on disk, untouched"
    with pytest.raises(ValueError) as e:
        load_model(old)
    assert "12" in str(e.value) or "in_features" in str(e.value)
    # and loading its weights directly into a 3-feature model fails rather than silently working
    state = torch.load(old / "model.pt")
    with pytest.raises(RuntimeError):
        ClientGCN(NUM_FEATURES).load_state_dict(state)


def test_the_new_model_directory_is_separate_from_the_frozen_one():
    from fdia.pipeline.p16_gnn3 import MODEL_DIR
    assert MODEL_DIR == "results/p16/gnn3" and not MODEL_DIR.startswith("results/p4")


# ---------------------------------------------------------------- 15-17. determinism and inputs
def test_the_same_inputs_give_the_same_features():
    ids = IDS[:6]
    D, rs, recs = deltas(6, seed=9), rolling_all(ids, rounds=3), trust_records(ids)
    first = node_features(ids, D, recs, rs, 3)
    for _ in range(4):
        assert np.array_equal(node_features(ids, D, recs, rs, 3), first)


def test_the_feature_module_reads_no_test_or_validation_data():
    tree = ast.parse((ROOT / "src/fdia/gnn/client_features.py").read_text())
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    for banned in ("eval", "attacks", "ground_truth", "data.split", "eval_sets", "plan"):
        assert not any(banned in m for m in mods), banned
    assert mods <= {"__future__", "typing", "numpy", "similarity.graph"}, mods


def test_labels_enter_only_as_the_supervised_target():
    """In the training pipeline the label is attached after the round, never into `x`."""
    src = (ROOT / "src/fdia/pipeline/p16_gnn3.py").read_text()
    collect = src[src.index("def collect"):src.index("def train(")]
    assert "_labels(plan" in collect
    assert collect.index("runner.run(") < collect.index("_labels(plan")      # after the round
    assert '"y": np.array(y)' in collect and '"x"' not in collect.split("_labels(plan")[1]


# ---------------------------------------------------------------- 18. the graph the GNN consumes
def test_the_gnn_consumes_the_step_three_dynamic_graph():
    from fdia.gnn.client_observer import ClientFeatureObserver
    src = inspect.getsource(ClientFeatureObserver.on_round_state)
    assert "self.coord.graphs[-1]" in src and "graph_edges(graph, ids)" in src
    ids = IDS[:6]
    rs = RollingSimilarity()
    rs.record(1, {("c00", "c01"): 0.9, ("c00", "c02"): 0.8, ("c03", "c04"): 0.5})
    g = build_dynamic_graph(ids, rs, 1)
    from fdia.gnn.features import graph_edges
    ei, _ = graph_edges(g.as_record(), ids)
    A = np.zeros((6, 6), bool)
    for s, d in zip(ei[0], ei[1]):
        A[int(s), int(d)] = True
    assert np.array_equal(A, g.adjacency())
