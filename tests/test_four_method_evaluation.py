"""The four-method comparison framework: identifiers, aggregation rules, isolation and leakage.

The expensive end-to-end comparison is exercised once and reused by the tests that need its artifact;
the rest check the rules and the boundaries directly.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fdia.decision.decider import Decider
from fdia.decision.methods import METHODS as PIPELINE_METHODS
from fdia.pipeline.p17_eval4 import METHODS, OUT_DIR, compare

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def comparison():
    """One full four-method comparison, run once for the whole module."""
    return compare(ROOT, scenario="A_single", seed=100, partition="iid", fraction=None, write=True)


# ---------------------------------------------------------------- identifiers and rules
def test_exactly_the_four_methods_exist():
    assert list(METHODS) == ["centralized", "fedavg", "fedavg_trust", "proposed"]
    assert [m["label"] for m in METHODS.values()] == [
        "Centralized MLP", "Standard FedAvg", "FedAvg + Trust", "Full Proposed"]


def test_each_method_declares_its_own_aggregation_rule():
    assert METHODS["fedavg"]["rule"] == "alpha_k = n_k / sum_j n_j"
    assert METHODS["fedavg_trust"]["rule"] == "alpha_k = T_k / sum_j T_j"
    assert METHODS["proposed"]["rule"] == "S_k = T_k (1 - P_k); alpha_k = S_k / sum_j S_j"
    assert METHODS["centralized"]["federated"] is False
    assert len({m["rule"] for m in METHODS.values()}) == 4           # no rule is shared


def test_the_centralized_model_takes_the_fifteen_features():
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p4 import _cfg
    from fdia.pipeline.p17_eval4 import train_centralized
    base = load_config(ROOT / "config/default.yaml")
    cfg = _cfg(ROOT, base, "A_single", 100, "test", "iid", None, {})
    prepared = prepare(cfg, ROOT, write=False)
    out = train_centralized(cfg, ROOT, prepared, epochs=2)
    first = next(m for m in out["model"].net if hasattr(m, "in_features"))
    assert first.in_features == 15
    assert cfg.fl.hidden_layers == [32, 16]
    assert out["training_positives"] > 0, "the central model must see positive examples too"
    assert out["selected_on"].startswith("validation")


# ---------------------------------------------------------------- the three aggregation rules
def _decider(kind: str, trust: dict, probs: dict, n: dict):
    ids = list(trust)
    trust_obs = SimpleNamespace(histories={m: SimpleNamespace(rounds=[{
        "round": 1, "clients": [{"client_id": c, "T": trust[c], "T_cur": trust[c], "T_mem": trust[c],
                                 "z": 0.0, "trust_variance": 0.0, "stability": 1.0, "reliability": 1.0,
                                 "excluded": False, "exclusion_reason": None, "suspicious": False}
                                for c in ids]}]) for m in ("M2", "M5")})
    gnn_obs = SimpleNamespace(predictions=[{"round": 1,
                                            "clients": {c: {"M8": {"p_malicious": probs[c]}} for c in ids}}])
    coord = SimpleNamespace(coordination_rounds=[{
        "round": 1, "groups": [], "similarity_threshold": 0.30,
        "client_indicators": {c: dict.fromkeys(("coord_1", "coord_2", "coord_3", "coord_4", "gate",
                                                "coordinated"), False) | {"group_id": None} for c in ids}}])
    updates = [SimpleNamespace(client_id=c, n_samples=n[c], delta=np.full(3, 1.0 + i))
               for i, c in enumerate(ids)]
    st = SimpleNamespace(round=1, updates=updates, canonical=(ids, np.stack([u.delta for u in updates])))
    if kind == "proposed":
        d = Decider(PIPELINE_METHODS["M8"], trust_obs, coord, gnn_obs, 0.6, 0.3, proposed=True)
    else:
        d = Decider(PIPELINE_METHODS["M2"], trust_obs, coord, gnn_obs, 0.6, 0.3, trust_only=True)
    return d(st)


def test_fedavg_trust_weights_by_trust_alone():
    trust = {"a": 0.8, "b": 0.2}
    out = _decider("trust_only", trust, {"a": 0.9, "b": 0.0}, {"a": 10, "b": 10_000})
    assert out.normalised["a"] == pytest.approx(0.8)              # T only: the probability is ignored
    assert out.normalised["b"] == pytest.approx(0.2)
    rows = {r["client_id"]: r for r in out.clients}
    assert rows["a"]["p_malicious"] is None                       # no GNN output takes part
    assert rows["a"]["n_effective"] is None                       # and no sample count
    assert all(r["excluded"] is False for r in rows.values())


def test_full_proposed_weights_by_trust_times_one_minus_probability():
    out = _decider("proposed", {"a": 0.8, "b": 0.2}, {"a": 0.5, "b": 0.0}, {"a": 10, "b": 10_000})
    s = {"a": 0.8 * 0.5, "b": 0.2 * 1.0}
    total = sum(s.values())
    assert out.normalised["a"] == pytest.approx(s["a"] / total)
    assert out.normalised["b"] == pytest.approx(s["b"] / total)


def test_the_two_trust_rules_differ_whenever_a_probability_is_non_zero():
    trust, probs, n = {"a": 0.5, "b": 0.5}, {"a": 0.8, "b": 0.0}, {"a": 100, "b": 100}
    t_only = _decider("trust_only", trust, probs, n).normalised
    prop = _decider("proposed", trust, probs, n).normalised
    assert t_only["a"] == pytest.approx(0.5)
    assert prop["a"] < 0.2, "the Proposed rule must use the probability, FedAvg + Trust must not"


def test_standard_fedavg_keeps_sample_weighting_and_no_decider():
    from fdia.fl.aggregation import AggregationInput, FedAvgAggregator
    from collections import OrderedDict
    import torch
    ref = OrderedDict(w=torch.zeros(2))
    inputs = [AggregationInput("a", 10, OrderedDict(w=torch.ones(2))),
              AggregationInput("b", 30, OrderedDict(w=torch.zeros(2)))]
    res = FedAvgAggregator().aggregate(inputs, ["a", "b"], ref)
    assert res.weights == {"a": pytest.approx(0.25), "b": pytest.approx(0.75)}
    # the Standard FedAvg arm builds no decider at all, so no trust, graph or GNN can reach it
    src = (ROOT / "src/fdia/pipeline/p17_eval4.py").read_text()
    fedavg_branch = src[src.index('if name == "fedavg":'):src.index("    else:\n        voltage")]
    assert "hooks, decider = [], None" in fedavg_branch
    for banned in ("voltage_trust", "client_gnn", "rolling_similarity", "build_components"):
        assert banned not in fedavg_branch, banned


def test_no_cross_method_aggregation_contamination():
    """A decider is exactly one rule, and the Proposed branch is reachable only through its own flag."""
    with pytest.raises(ValueError):
        Decider(PIPELINE_METHODS["M8"], proposed=True, trust_only=True)
    tree = ast.parse((ROOT / "src/fdia/decision/decider.py").read_text())
    fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {"__call__", "_proposed", "_trust_only"} <= fns
    # checked on identifiers, not text: the row records p_malicious as None, which a substring scan
    # would wrongly read as the GNN taking part
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_trust_only")
    attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    assert "predictions" not in attrs, "FedAvg + Trust reached the GNN predictions"
    assert "p_thr" not in attrs and "cap" not in attrs and "n_eff" not in names
    assigned = [t.id for n in ast.walk(fn) if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)]
    assert "p_k" not in assigned


# ---------------------------------------------------------------- protocol, splits and leakage
def test_all_four_methods_share_one_protocol(comparison):
    p = comparison["protocol"]
    assert (p["train"], p["validation"], p["test"]) == (700, 150, 150)
    assert p["records"] == 1000 and p["rounds"] == 30
    assert p["model"] == "MLP 15 -> 32 -> 16 -> 1"
    assert p["test_used_for"] == "final scoring only"
    # one test protocol, applied identically: every method reports the same scopes over the same counts
    counts = {m: {s: v["records"] for s, v in r["test"]["scopes"].items()}
              for m, r in comparison["results"].items()}
    assert len({json.dumps(c, sort_keys=True) for c in counts.values()}) == 1, counts


def test_the_test_split_is_not_used_for_training_or_selection():
    src = (ROOT / "src/fdia/pipeline/p17_eval4.py").read_text()
    tree = ast.parse(src)
    central = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name == "train_centralized")
    body = ast.get_source_segment(src, central)
    assert 'eval_sets["val"]' in body, "the centralized arm must select on validation"
    assert 'eval_sets["test"]' not in body, "the centralized arm read the test split"
    # The test split is only ever scored at the end or hashed for the comparability proof. Both are
    # read-only; neither trains anything, selects a model or fits a scaler.
    uses = [l.strip() for l in src.splitlines() if 'eval_sets["test"]' in l]
    assert len(uses) == 4, uses
    for line in uses:
        assert ("evaluate_eval_set" in line or "test_set_digest" in line
                or line.startswith('"test"')), line
    digest = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "test_set_digest")
    body = ast.get_source_segment(src, digest)
    assert "sha256" in body and "records" in body                  # it only hashes the records
    for banned in ("backward", "opt.", "load_state_dict", "fit("):
        assert banned not in body, banned


def test_the_federated_methods_do_not_read_the_test_set_during_training():
    from fdia.fl.runner import ExperimentRunner
    import inspect
    src = inspect.getsource(ExperimentRunner.run)
    assert 'if self.uses_test_set else None' in src                # per-round test scores are opt-in
    assert "self.uses_test_set" in src


# ---------------------------------------------------------------- the artifacts
def test_every_method_produces_record_level_metrics(comparison):
    for name, res in comparison["results"].items():
        scopes = res["test"]["scopes"]
        for scope in ("original", "derived_attack", "full", "balanced"):
            assert scope in scopes, (name, scope)
        b = scopes["balanced"]
        for metric in ("accuracy", "precision", "recall", "f1", "confusion"):
            assert metric in b, (name, metric)
        c = b["confusion"]
        assert sum(c.values()) == b["records"]
        assert (c["tp"] + c["tn"]) / b["records"] == pytest.approx(b["accuracy"], abs=1e-9)


def test_clean_and_attacked_test_records_are_reported_separately(comparison):
    for name, res in comparison["results"].items():
        scopes = res["test"]["scopes"]
        assert scopes["original"]["records"] == 150                # clean held-out records
        assert scopes["derived_attack"]["records"] == 450          # controlled FDIA copies
        assert scopes["full"]["records"] == 600
        assert "clean" in scopes["original"]["scope_definition"]


def test_the_gnn_metrics_are_client_level_and_only_for_the_proposed_method(comparison):
    assert "gnn_client_level" not in comparison["results"]["fedavg"]
    assert "gnn_client_level" not in comparison["results"]["fedavg_trust"]
    assert "gnn_client_level" not in comparison["results"]["centralized"]
    g = comparison["results"]["proposed"]["gnn_client_level"]
    assert g["level"] == "client" and g["unit"] == "client-round"
    for metric in ("accuracy", "precision", "recall", "f1", "confusion"):
        assert metric in g
    assert g["nodes"] == 30 * 10                                   # rounds x clients
    assert sum(g["confusion"].values()) == g["nodes"]
    # the two levels count different things, so their confusion matrices are not the same object
    rec = comparison["results"]["proposed"]["test"]["scopes"]["balanced"]
    assert sum(rec["confusion"].values()) == rec["records"]
    assert g["confusion"] != rec["confusion"]
    assert g["attackers"] != rec["confusion"]["tp"] + rec["confusion"]["fn"]
    assert "not a record-level" in g["note"]


def test_the_thirty_round_trend_is_available_for_the_federated_methods(comparison):
    for name in ("fedavg", "fedavg_trust", "proposed"):
        rounds = comparison["results"][name]["rounds"]
        assert len(rounds) == 30
        assert [r["round"] for r in rounds] == list(range(1, 31))
        for r in rounds:
            assert r["method"] == name
            assert set(r["validation"]) >= {"loss", "accuracy"}
            assert isinstance(r["global_sha256"], str) and len(r["global_sha256"]) == 64
    assert len(comparison["results"]["centralized"]["rounds"]) == 60   # epochs, not FL rounds


def test_each_method_keeps_its_own_artifact_and_identifier(comparison):
    hashes = {}
    for name, res in comparison["results"].items():
        assert res["method"] == name
        assert res["label"] == METHODS[name]["label"]
        hashes[name] = res["global_sha256"]
    federated = {k: v for k, v in hashes.items() if k != "centralized"}
    assert len(set(federated.values())) == 3, "two federated methods produced the identical model"
    assert (ROOT / OUT_DIR / "comparison.json").exists()


def test_the_comparison_is_deterministic():
    a = compare(ROOT, scenario="A_single", seed=100, partition="iid", fraction=None, write=False)
    b = compare(ROOT, scenario="A_single", seed=100, partition="iid", fraction=None, write=False)
    for name in METHODS:
        assert a["results"][name]["test"]["scopes"]["balanced"] == \
            b["results"][name]["test"]["scopes"]["balanced"], name
        assert a["results"][name]["global_sha256"] == b["results"][name]["global_sha256"], name


def test_the_proposed_arm_runs_the_real_live_path():
    """It must not be a re-implementation of the formula for evaluation purposes."""
    src = (ROOT / "src/fdia/pipeline/p17_eval4.py").read_text()
    assert "build_components(" in src and "client_gnn=rolling" in src
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for banned in ("S_k", "alpha_k"):
        assert banned not in names, f"{banned} is recomputed in the evaluation module"
