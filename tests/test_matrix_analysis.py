"""Guards on the Step-10 analysis: it must stay read-only and must not fudge undefined metrics.

These tests do not re-derive the research findings. They check the properties that would make the
findings wrong: that nulls are not read as zeros, that no confusion matrix is averaged, that the
degenerate configurations never enter a primary figure, and that the stored artifacts are untouched.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from src.fdia.analysis import matrix_analysis as A

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/p17/analysis/analysis.json"
MODULE = ROOT / "src/fdia/analysis/matrix_analysis.py"

pytestmark = pytest.mark.skipif(not ANALYSIS.exists(),
                                reason="the analysis artifact has not been built")


@pytest.fixture(scope="module")
def doc() -> dict:
    return json.loads(ANALYSIS.read_text())


@pytest.fixture(scope="module")
def runs() -> list[dict]:
    return A.load(ROOT)


def test_the_analysis_covers_every_completed_configuration(doc, runs):
    assert doc["source"]["runs"] == 312
    assert doc["A_overall_primary"]["configurations"] == 276
    assert doc["J_degenerate_stress"]["configurations"] == 36
    assert len(runs) == 312


def test_the_primary_and_degenerate_sets_are_disjoint_and_complete(runs):
    primary, degenerate = A.split(runs)
    pi = {r["experiment_id"] for r in primary}
    di = {r["experiment_id"] for r in degenerate}
    assert not pi & di
    assert len(pi | di) == 312
    assert all(r["degenerate_reason"] == "attacker_majority" for r in degenerate)
    # The rule, re-derived rather than trusted.
    for r in runs:
        majority = r["attacker_count"] > r["client_count"] / 2
        assert majority == (r["experiment_id"] in di)


def test_no_degenerate_configuration_reaches_a_primary_figure(doc, runs):
    _, degenerate = A.split(runs)
    ids = {r["experiment_id"] for r in degenerate}
    for block in ("A_overall_primary", "B_pairwise", "C_scenario", "D_client_count",
                  "E_partition", "I_convergence"):
        text = json.dumps(doc[block])
        for eid in ids:
            assert eid not in text, f"{eid} appears in {block}"
    # F and G and H carry both, but under separate keys.
    for block in ("F_gnn", "G_trust_and_aggregation", "H_graph"):
        assert "primary" in doc[block] and "degenerate_stress_analysis" in doc[block]


def test_an_undefined_metric_is_never_read_as_zero(runs):
    """The `original` scope has no positives, so recall and F1 are null there."""
    r = runs[0]
    assert A.metric(r, "proposed", "recall", "original") is None
    assert A.metric(r, "proposed", "f1", "original") is None
    assert A.metric(r, "proposed", "f1", "balanced") is not None
    d = A.describe([0.5, None, 0.7])
    assert d["n"] == 2 and d["undefined"] == 1
    assert d["mean"] == pytest.approx(0.6)


def test_the_module_never_coerces_a_missing_metric_with_or_zero():
    """A structural check: no `or 0.0` fallback on a metric read, which would hide a null."""
    tree = ast.parse(MODULE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for value in node.values:
                if isinstance(value, ast.Constant) and value.value == 0.0:
                    src = ast.get_source_segment(MODULE.read_text(), node) or ""
                    pytest.fail(f"a metric read falls back to 0.0: {src}")


def test_the_aggregate_blocks_hold_no_averaged_confusion_matrix(doc):
    paths = []

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "confusion":
                    paths.append(f"{p}.{k}")
                walk(v, f"{p}.{k}")
        elif isinstance(o, list):
            for v in o:
                walk(v, p + "[]")

    for block in ("A_overall_primary", "B_pairwise", "C_scenario", "D_client_count",
                  "E_partition"):
        walk(doc[block], block)
    assert paths == [], paths
    # Pooled counts are integers, which a mean would not be.
    for m in A.METHOD_ORDER:
        counts = doc["A_overall_primary"]["pooled_counts"][m]["pooled_confusion_counts"]
        assert all(isinstance(v, int) for v in counts.values())
        assert sum(counts.values()) == 276 * 300


def test_the_paired_comparisons_use_the_same_configurations(doc):
    for pair, blk in doc["B_pairwise"]["configuration_level"].items():
        for metric in A.METRICS:
            r = blk[metric]
            assert r["n"] == 276, (pair, metric)
            assert r["better_n"] + r["tied_n"] + r["worse_n"] == 276
            assert r["better_pct"] + r["tied_pct"] + r["worse_pct"] == pytest.approx(100.0)


def test_the_stored_identities_hold_in_the_client_round_records(runs):
    """S_k = T(1-P) and sum(alpha) = 1, which Analysis G relies on rather than asserts."""
    for r in runs[:20]:
        for entry in r["methods"]["proposed"]["client_rounds"]:
            rows = entry["clients"]
            for x in rows:
                assert x["S_k"] == pytest.approx(x["T"] * (1.0 - x["p_malicious"]), abs=1e-9)
            assert sum(x["alpha_k"] for x in rows) == pytest.approx(1.0, abs=1e-9)


def test_no_stored_graph_edge_is_below_the_eligibility_threshold(runs):
    for r in runs[:20]:
        for entry in r["methods"]["proposed"]["graph_rounds"]:
            assert entry["min_similarity"] == 0.30
            assert entry["top_k"] == max(0, min(4, r["client_count"] - 1))
            for e in entry["edges"]:
                assert e["weight"] >= 0.30


def test_the_analysis_declares_what_the_graph_artifacts_do_not_contain(doc):
    """Eligible-but-unselected pairs are not stored, and the analysis must say so."""
    note = doc["H_graph"]["what_is_stored"]
    assert "not stored" in note and "eligible" in note
    for block in ("primary", "degenerate_stress_analysis"):
        assert "eligible_edges" not in doc["H_graph"][block]


def test_the_conclusion_verdicts_follow_their_own_rule(doc):
    k = doc["K_conclusion"]
    for q in ("q1_proposed_vs_standard_fedavg", "q2_proposed_vs_fedavg_trust",
              "q1b_proposed_vs_centralized_mlp"):
        v = k[q]
        positive = (v["mean_difference"] > 0 and v["median_difference"] > 0
                    and v["better_pct"] > v["worse_pct"])
        negative = (v["mean_difference"] < 0 and v["median_difference"] < 0
                    and v["worse_pct"] > v["better_pct"])
        expected = "yes" if positive else ("no" if negative else "mixed")
        assert v["answer"] == expected, (q, v)


def test_the_conclusion_does_not_claim_an_advantage_the_scenarios_do_not_show(doc):
    q3 = doc["K_conclusion"]["q3_by_scenario"]
    for s, v in q3["per_scenario"].items():
        claimed = s in q3["beats_both_federated_baselines_in"]
        assert claimed == (v["vs_fedavg"] > 0 and v["vs_fedavg_trust"] > 0)
    assert set(q3["beats_both_federated_baselines_in"]) | set(q3["does_not_in"]) == \
        set(q3["per_scenario"])


def test_the_roc_auc_is_recomputable_from_the_stored_probabilities(runs):
    primary, _ = A.split(runs)
    sample = primary[:30]
    a, h = [], []
    for r in sample:
        attackers = set(r["attacker_ids"] or ())
        for entry in r["methods"]["proposed"]["client_rounds"]:
            for x in entry["clients"]:
                (a if x["client_id"] in attackers else h).append(x["p_malicious"])
    a, h = np.asarray(a), np.asarray(h)
    # A direct rank computation, independent of the module's Mann-Whitney route.
    from scipy import stats as st
    ranks = st.rankdata(np.concatenate([a, h]))
    auc = (ranks[:a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * h.size)
    assert 0.0 <= auc <= 1.0
    assert auc > 0.5, "the stored probabilities do not rank attackers above honest clients at all"


def test_the_analysis_writes_nothing_into_the_matrix_artifacts():
    """The module must not open a matrix artifact for writing, nor build one."""
    tree = ast.parse(MODULE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {
                "write_text", "write_bytes", "unlink", "mkdir", "rename", "replace"}:
            pytest.fail(f"the analysis module calls {node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "open":
            args = [a for a in node.args[1:]] + [k.value for k in node.keywords
                                                 if k.arg == "mode"]
            for a in args:
                if isinstance(a, ast.Constant) and "w" in str(a.value):
                    pytest.fail("the analysis module opens a file for writing")
