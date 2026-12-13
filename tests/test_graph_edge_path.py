"""The path from client update vectors to the adjacency the GCN receives, on vectors with known cosines.

The existing P12 tests cover the 0.8 comparison on a single pair. What they do not cover is the whole path:
a known set of update vectors -> cosine matrix -> fixed-threshold edges -> the per-round graph record the
detector writes -> the edge_index/edge_weight the GNN is given -> message passing actually using them. An
edge correctly constructed and then lost on any of those hops would leave every earlier test green, which
is exactly the failure mode these tests exist to exclude.

The vectors below are fixed and chosen so that some pairwise cosines sit above 0.8 and some well below, with
the expected edge set derivable by hand rather than from the implementation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fdia.coordination.graph import build_graph, cosine_matrix

THRESHOLD = 0.8
IDS = ["c00", "c01", "c02", "c03", "c04"]


def known_updates() -> np.ndarray:
    """Five 6-dimensional update vectors with hand-computable pairwise cosines.

    c00, c01, c02 lie within a narrow cone about e0 (every pair above 0.8); c03 is orthogonal to that cone
    and c04 points away from it, so neither can reach the threshold with anything.
    """
    def cone(angle_deg: float) -> np.ndarray:
        t = math.radians(angle_deg)
        return np.array([math.cos(t), math.sin(t), 0.0, 0.0, 0.0, 0.0])

    return np.stack([
        cone(0.0),                                            # c00
        cone(10.0),                                           # c01  cos(c00,c01) = cos 10deg = 0.9848
        cone(20.0),                                           # c02  cos(c00,c02) = cos 20deg = 0.9397
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),             # c03  orthogonal to the cone
        np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),            # c04  opposite the cone
    ])


EXPECTED_EDGES = {(0, 1), (0, 2), (1, 2)}          # the three cone pairs, cosines 0.9848 / 0.9397 / 0.9848


def test_the_known_cosines_are_what_the_implementation_computes():
    S = cosine_matrix(known_updates())
    assert S[0, 1] == pytest.approx(math.cos(math.radians(10)), abs=1e-12)
    assert S[0, 2] == pytest.approx(math.cos(math.radians(20)), abs=1e-12)
    assert S[1, 2] == pytest.approx(math.cos(math.radians(10)), abs=1e-12)
    assert S[0, 3] == pytest.approx(0.0, abs=1e-12)
    assert S[0, 4] == pytest.approx(-1.0, abs=1e-12)
    above = {(i, j) for i in range(5) for j in range(i + 1, 5) if S[i, j] > THRESHOLD}
    assert above == EXPECTED_EDGES, "the fixture must contain pairs on both sides of the threshold"


def test_the_expected_edges_are_constructed_at_the_fixed_threshold():
    g = build_graph(known_updates(), kappa=3.0, fixed_threshold=THRESHOLD)
    assert {(min(a, b), max(a, b)) for a, b, _ in g.edges()} == EXPECTED_EDGES
    assert g.theta == THRESHOLD
    for a, b, w in g.edges():
        assert w == pytest.approx(g.S[a, b])
    assert not g.A.diagonal().any() and np.array_equal(g.A, g.A.T)
    # the isolated clients are isolated because of their own similarities, not because of a side effect
    assert g.degree().tolist() == [2, 2, 2, 0, 0]


def test_the_detector_records_those_edges_in_its_round_graph():
    """The detector is the only producer of the per-round graph the rest of the pipeline reads."""
    from pathlib import Path
    from fdia.coordination.detector import CoordinationDetector
    from fdia.pipeline.p3 import load_coordination_thresholds
    from fdia.pipeline.p9_demo import build_demo_cfg
    # The demonstration's own configuration, so theta_rho and pi are the calibrated values the demonstration
    # actually runs with rather than literals invented here.
    cfg = build_demo_cfg(Path("."), num_clients=5, rounds=3, seed=900)
    theta_rho, pi, _, _ = load_coordination_thresholds(cfg, Path("."))
    det = CoordinationDetector(cfg.coordination, k=5, seed=0, theta_rho=theta_rho, pi=pi,
                               fixed_similarity_threshold=THRESHOLD)
    m5 = [{"client_id": c, "z": 0.0, "excluded": False, "exclusion_reason": None} for c in IDS]
    _, graph = det.observe(1, IDS, known_updates(), m5)
    assert graph["fixed_similarity_threshold"] == THRESHOLD
    assert graph["edge_comparison"] == "similarity > threshold"
    got = {(IDS.index(e["source"]), IDS.index(e["target"])) for e in graph["edges"]}
    assert {(min(a, b), max(a, b)) for a, b in got} == EXPECTED_EDGES
    assert graph["degree"] == {"c00": 2, "c01": 2, "c02": 2, "c03": 0, "c04": 0}
    assert graph["graph_density"] == pytest.approx(3 / 10)


def test_the_edges_reach_the_gnn_edge_index_unchanged():
    from fdia.gnn.features import graph_edges
    g = build_graph(known_updates(), kappa=3.0, fixed_threshold=THRESHOLD)
    graph = {"edges": [{"source": IDS[a], "target": IDS[b], "weight": w} for a, b, w in g.edges()]}
    ei, ew = graph_edges(graph, IDS)
    assert ei.shape == (2, 2 * len(EXPECTED_EDGES))            # both directions, no edge dropped
    assert ew.shape == (2 * len(EXPECTED_EDGES),)
    A = np.zeros((5, 5), dtype=bool)
    for s, d in zip(ei[0], ei[1]):
        A[int(s), int(d)] = True
    assert np.array_equal(A, g.A), "the adjacency the GNN receives differs from the one constructed"
    for s, d, w in zip(ei[0], ei[1], ew):
        assert float(w) == pytest.approx(float(g.S[int(s), int(d)]), abs=1e-6)


def test_the_gcn_actually_uses_the_edges_it_is_given():
    """Message passing must depend on the edge list: identical features, edges versus none, must differ.

    Without this, an edge list could reach the network and still be ignored, and every assertion above
    would still pass.
    """
    from fdia.gnn.features import graph_edges
    from fdia.gnn.model import build_gcn
    g = build_graph(known_updates(), kappa=3.0, fixed_threshold=THRESHOLD)
    graph = {"edges": [{"source": IDS[a], "target": IDS[b], "weight": w} for a, b, w in g.edges()]}
    ei, ew = graph_edges(graph, IDS)
    model = build_gcn(seed=0)
    x = torch.arange(5 * 12, dtype=torch.float32).reshape(5, 12) / 60.0
    with_edges = model.proba(x, torch.from_numpy(ei), torch.from_numpy(ew))
    empty_i = torch.zeros((2, 0), dtype=torch.int64)
    empty_w = torch.zeros((0,), dtype=torch.float32)
    without = model.proba(x, empty_i, empty_w)
    # the three connected clients see their neighbours; the two isolated ones cannot
    assert not torch.allclose(with_edges[:3], without[:3], atol=1e-6)
    assert torch.allclose(with_edges[3:], without[3:], atol=1e-6)


def test_no_edge_appears_where_no_pair_passes_the_threshold():
    """The complement of the test above: the construction invents nothing."""
    D = np.eye(5) * 2.0                                  # mutually orthogonal updates, every cosine 0
    g = build_graph(D, kappa=3.0, fixed_threshold=THRESHOLD)
    assert g.edges() == [] and g.A.sum() == 0
    from fdia.gnn.features import graph_edges
    ei, ew = graph_edges({"edges": []}, IDS)
    assert ei.shape == (2, 0) and ew.shape == (0,)
