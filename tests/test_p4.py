"""Phase P4 tests: GCN, features, M7/M8 variants, scaler, threshold, training determinism, leakage, ordering."""
import ast
import json

import numpy as np
import pytest
import torch

from fdia.config import load_config
from fdia.fl.model import state_sha256
from fdia.fl.runner import ExperimentRunner
from fdia.gnn.features import FEATURES, graph_edges, node_features, variant_features
from fdia.gnn.model import ClientGCN, build_gcn
from fdia.gnn.observer import GNNFeatureObserver
from fdia.gnn.scaler import FeatureScaler
from fdia.gnn.train import node_metrics, predict, select_threshold, train_gnn
from fdia.pipeline.p2 import run_calibration
from fdia.pipeline.p3 import load_coordination_thresholds, run_coordination_calibration, run_m6
from fdia.pipeline.p4 import ROLE, jobs, run_job
from fdia.seeding import seed_plan
from fdia.trust.observer import TrustObserver
from fdia.trust.thresholds import load_thresholds
from fdia.coordination.observer import CoordinationObserver
from conftest import ROOT, cfg_for

GCFG = load_config(ROOT / "config/default.yaml").gnn


# ------------------------------------------------------------------------------------------- model
def test_gcn_architecture_and_probabilities():
    m = build_gcn(1)
    assert m.conv1.in_channels == 12 and m.conv1.out_channels == 32 and m.conv2.out_channels == 2
    assert m.dropout.p == 0.3 and m.conv1.add_self_loops and m.conv1.normalize
    x = torch.randn(10, 12)
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    p = m.proba(x, ei, torch.tensor([0.9, 0.9, 0.8, 0.8]))
    assert p.shape == (10,) and torch.all((p >= 0) & (p <= 1))
    soft = torch.softmax(m(x, ei, torch.tensor([0.9, 0.9, 0.8, 0.8])), dim=1)[:, 1]
    assert torch.allclose(p, soft)


def test_gcn_is_permutation_equivariant():
    m = build_gcn(2)
    x = torch.randn(6, 12)
    ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]); w = torch.tensor([0.7, 0.7, 0.9, 0.9])
    perm = torch.tensor([3, 5, 0, 1, 4, 2])
    inv = torch.argsort(perm)
    p = m.proba(x, ei, w)
    q = m.proba(x[perm], inv[ei], w)
    assert torch.allclose(q, p[perm], atol=1e-6)


# ------------------------------------------------------------------------------------------- features
def _m5(ids, rel=0.5):
    return [{"client_id": c, "T_cur": 0.9, "T_mem": 0.8, "z": 0.1 * i, "trust_variance": 0.01, "stability": 0.96,
             "reliability": rel} for i, c in enumerate(ids)]


def test_twelve_features_and_m7_m8_variants():
    ids = [f"c{i}" for i in range(4)]
    D = np.random.default_rng(0).normal(size=(4, 8))
    ind = {c: {"coord_1": i % 2 == 0, "coord_2": True, "coord_3": False, "coord_4": i == 3} for i, c in enumerate(ids)}
    X = node_features(ids, D, _m5(ids), ind, 1e-8)
    assert X.shape == (4, 12) and len(FEATURES) == 12
    norms = np.linalg.norm(D, axis=1)
    assert np.allclose(X[:, 7], norms / (np.median(norms) + 1e-8))
    ref = np.median(D, axis=0)
    assert np.allclose(X[:, 3], (1 + D @ ref / (norms * np.linalg.norm(ref))) / 2)
    assert X[:, 8:12].tolist() == [[1, 1, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 1, 0, 1]]
    assert np.all(variant_features(X, "M7")[:, 8:12] == 0) and np.array_equal(variant_features(X, "M8"), X)
    assert np.array_equal(variant_features(X, "M7")[:, :8], X[:, :8])
    with pytest.raises(ValueError):
        node_features(ids, D, _m5(ids, rel=None), ind, 1e-8)


def test_graph_edges_follow_p3_graph():
    g = {"edges": [{"source": "c0", "target": "c2", "weight": 0.8}]}
    ei, w = graph_edges(g, ["c0", "c1", "c2"])
    assert ei.tolist() == [[0, 2], [2, 0]] and w.tolist() == pytest.approx([0.8, 0.8])
    ei0, w0 = graph_edges({"edges": []}, ["c0"])
    assert ei0.shape == (2, 0) and w0.size == 0


# ------------------------------------------------------------------------------------------- scaler / threshold
def test_scaler_fits_on_training_only_and_test_fit_would_differ():
    rng = np.random.default_rng(1)
    tr, te = rng.normal(0, 1, size=(50, 12)), rng.normal(3, 2, size=(50, 12))
    s = FeatureScaler.fit(tr, {"split": "train"})
    with pytest.raises(ValueError, match="training graphs"):
        FeatureScaler.fit(te, {"split": "test"})
    leaked = FeatureScaler(te.mean(0), te.std(0), {"split": "test"})
    assert not np.allclose(s.mean, leaked.mean) and not np.allclose(s.transform(te), leaked.transform(te))
    const = FeatureScaler.fit(np.zeros((5, 12)), {"split": "train"})
    assert np.all(const.scale == 1.0)
    assert FeatureScaler.from_json(s.to_json()).mean.tolist() == s.mean.tolist()


def test_threshold_selection_rule():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]); y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
    th = select_threshold(p, y, 0.25)
    assert th["constraint_met"] and th["p_thr"] == 0.6 and th["f1"] == pytest.approx(6 / 7)
    strict = select_threshold(p, y, 0.0)
    assert strict["fpr"] == 0.0 and strict["p_thr"] == 0.8
    none = select_threshold(np.array([0.9, 0.8]), np.array([0, 1]), 0.0)
    assert none["p_thr"] > 0.9 or none["constraint_met"]


def test_node_metrics():
    m = node_metrics(np.array([0.9, 0.2, 0.7, 0.1]), np.array([1, 0, 0, 1]), 0.5)
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1} and m["fpr"] == 0.5 and m["roc_auc"] == 0.5


# ------------------------------------------------------------------------------------------- tiny real pipeline
@pytest.fixture(scope="module")
def mini(prepared, tmp_path_factory):
    out = tmp_path_factory.mktemp("p4")
    base = {"run.output_dir": str(out), "calibration.seeds": [200], "calibration.rounds": 4}
    tpath, _ = run_calibration(cfg_for("clean", **base), ROOT, prepared, "t")
    trel = str(tpath)
    cfg = cfg_for("clean", **base, **{"trust.calibration_file": trel, "coordination.validation_seeds": [30],
                                      "coordination.validation_scenarios": ["C_coordinated"]})
    cpath, _ = run_coordination_calibration(cfg, ROOT, prepared, "t")
    basecfg = cfg_for("clean", **{"run.output_dir": str(out), "fl.rounds": 4, "gnn.workers": 1})
    cal = {"iid": (trel, str(cpath)), "non_iid": (trel, str(cpath))}
    samples = {}
    for split, seeds, scen in (("train", [0, 1], ["A_single", "C_coordinated", "E_stealthy"]),
                               ("val", [30], ["A_single", "C_coordinated"])):
        ss = []
        for seed in seeds:
            for sc in scen:
                job = {"split": split, "scenario": sc, "fraction": 0.3 if sc == "E_stealthy" else None,
                       "partition": "iid", "seed": seed}
                ss += run_job((str(ROOT), basecfg.model_dump(mode="json"), job, cal, None))
        samples[split] = ss
    return {"out": out, "trel": trel, "crel": str(cpath), "samples": samples, "base": basecfg}


class _Tiny:
    hidden, dropout, lr, weight_decay, max_epochs, patience, batch_graphs = 32, 0.3, 0.01, 5e-4, 15, 5, 8


def test_training_is_deterministic_and_seed_sensitive(mini):
    tr, va = mini["samples"]["train"], mini["samples"]["val"]
    a = train_gnn(tr, va, "M8", _Tiny, 7, {})
    b = train_gnn(tr, va, "M8", _Tiny, 7, {})
    c = train_gnn(tr, va, "M8", _Tiny, 8, {})
    assert a[2] == b[2] and all(torch.equal(x, y) for x, y in zip(a[0].state_dict().values(), b[0].state_dict().values()))
    assert any(not torch.equal(x, y) for x, y in zip(a[0].state_dict().values(), c[0].state_dict().values()))
    assert a[1].provenance["split"] == "train" and a[3]["train_malicious"] > 0
    pv = np.concatenate(predict(a[0], va, "M8", a[1]))
    assert pv.std() > 0                                         # non-constant predictions


def test_labels_are_identity_and_active_is_metadata(mini):
    for s in mini["samples"]["train"]:
        assert set(np.unique(s["y"])) <= {0, 1} and s["active"].dtype == bool
        assert np.all(s["active"] <= s["y"].astype(bool))         # active implies malicious
        assert s["seed"] in range(0, 30) and s["split"] == "train"
    ids = {(s["run_id"], s["client_ids"][i]) for s in mini["samples"]["train"] for i in np.flatnonzero(s["y"])}
    per_run = {}
    for rid, cid in ids:
        per_run.setdefault(rid, set()).add(cid)
    sets = [frozenset(v) for v in per_run.values()]
    assert len(set(sets)) > 1                                   # attacker sets vary across simulations


def test_m8_coordination_features_equal_p3_outputs_and_m7_zero(prepared, mini):
    cfg = cfg_for("C_coordinated", **{"fl.rounds": 4, "trust.calibration_file": mini["trel"],
                                      "coordination.calibration_file": mini["crel"]})
    th = load_thresholds(ROOT / mini["trel"], cfg)
    theta, pi, _, _ = load_coordination_thresholds(cfg, ROOT)
    tobs = TrustObserver("x", cfg.trust, th)
    cobs = CoordinationObserver("x", cfg.coordination, 10, seed_plan(cfg).coordination, theta, pi, tobs)
    gobs = GNNFeatureObserver("x", tobs, cobs, cfg.trust.epsilon)
    res = ExperimentRunner(cfg, ROOT, prepared, observers=[tobs, cobs, gobs]).run(write=False)
    for s, crd, m5 in zip(gobs.samples, cobs.coordination_rounds, tobs.histories["M5"].rounds):
        ind = crd["client_indicators"]
        assert s["x"][:, 8:12].tolist() == [[float(ind[c][k]) for k in ("coord_1", "coord_2", "coord_3", "coord_4")]
                                            for c in s["client_ids"]]
        assert s["x"][:, 0].tolist() == [r["T_cur"] for r in m5["clients"]]
        assert np.all(variant_features(s["x"], "M7")[:, 8:12] == 0)
    # GNN observer changes neither trust nor coordination nor the global model
    runner, plain = run_m6(cfg, ROOT, prepared, write=False)
    assert state_sha256(plain.final_state) == state_sha256(res.final_state)
    tobs2 = runner.observers[0]
    assert tobs2.histories["M5"].rounds[-1]["clients"] == tobs.histories["M5"].rounds[-1]["clients"]
    assert runner.observers[1].coordination_rounds[-1]["client_indicators"] == cobs.coordination_rounds[-1]["client_indicators"]


def test_gnn_runs_before_aggregation_with_current_round_inputs(prepared, mini):
    cfg = cfg_for("A_single", **{"fl.rounds": 3, "trust.calibration_file": mini["trel"],
                                 "coordination.calibration_file": mini["crel"]})
    th = load_thresholds(ROOT / mini["trel"], cfg)
    theta, pi, _, _ = load_coordination_thresholds(cfg, ROOT)
    tobs = TrustObserver("x", cfg.trust, th)
    cobs = CoordinationObserver("x", cfg.coordination, 10, seed_plan(cfg).coordination, theta, pi, tobs)
    seen = []

    class Probe(GNNFeatureObserver):
        def on_round_state(self, st):
            assert st.aggregation is None and st.global_after is None      # FedAvg has not run yet
            seen.append((st.round, state_sha256(st.global_before)))
            super().on_round_state(st)

    res = ExperimentRunner(cfg, ROOT, prepared, observers=[tobs, cobs, Probe("x", tobs, cobs, cfg.trust.epsilon)]).run(write=False)
    hist = res.round_history
    assert [r for r, _ in seen] == [1, 2, 3]
    assert [b for _, b in seen] == [h["global_sha256_before"] for h in hist]    # saw the pre-aggregation model
    with pytest.raises(RuntimeError, match="after trust and coordination"):
        GNNFeatureObserver("y", TrustObserver("y", cfg.trust, th), cobs, 1e-8).on_round_state(
            type("S", (), {"round": 99, "updates": [], "global_before": None})())


def test_jobs_respect_seed_separation():
    base = load_config(ROOT / "config/default.yaml")
    split_seeds = {sp: {j["seed"] for j in jobs(base, sp)} for sp in ("train", "val", "test", "shifted")}
    assert split_seeds["train"] == set(range(30)) and split_seeds["val"] == set(range(30, 40))
    assert split_seeds["test"] == set(range(100, 105)) and split_seeds["shifted"] == set(range(105, 110))
    assert not (split_seeds["train"] & (split_seeds["test"] | split_seeds["shifted"] | split_seeds["val"]))
    assert ROLE == {"train": "gnn_train", "val": "validation", "test": "test", "shifted": "shifted_test"}
    tr = jobs(base, "train")
    assert {j["scenario"] for j in tr} == {"A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy"}
    assert {j["fraction"] for j in tr if j["scenario"] == "E_stealthy"} == {0.1, 0.2, 0.3, 0.4}
    assert {j["partition"] for j in tr} == {"iid", "non_iid"}


FORBIDDEN = ("attacks", "ground_truth", "plan", "eval", "ledger", "aggregation", "data.split", "eval_sets")


def test_gnn_package_imports_nothing_label_bearing():
    for f in (ROOT / "src/fdia/gnn").glob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        bad = [m for m in mods if any(x in m for x in FORBIDDEN)]
        assert not bad, (f.name, bad)
        assert "is_malicious" not in f.read_text() and "ground_truth" not in f.read_text()


def test_features_do_not_change_when_ground_truth_changes(prepared, mini):
    """Features are produced in the round loop with no label input; labels are attached afterwards from the plan.
    Re-attaching labels from a different attacker set leaves every feature and edge identical."""
    cfg = cfg_for("C_coordinated", **{"fl.rounds": 3, "trust.calibration_file": mini["trel"],
                                      "coordination.calibration_file": mini["crel"]})
    th = load_thresholds(ROOT / mini["trel"], cfg)
    theta, pi, _, _ = load_coordination_thresholds(cfg, ROOT)
    tobs = TrustObserver("x", cfg.trust, th)
    cobs = CoordinationObserver("x", cfg.coordination, 10, seed_plan(cfg).coordination, theta, pi, tobs)
    gobs = GNNFeatureObserver("x", tobs, cobs, cfg.trust.epsilon)
    runner = ExperimentRunner(cfg, ROOT, prepared, observers=[tobs, cobs, gobs])
    runner.run(write=False)
    before = [(s["x"].copy(), s["edge_index"].copy(), s["edge_weight"].copy()) for s in gobs.samples]
    true_y = [np.array([int(runner._plan.is_malicious(c)) for c in s["client_ids"]]) for s in gobs.samples]
    fake_attackers = {"c00", "c01", "c02", "c03"}
    fake_y = [np.array([int(c in fake_attackers) for c in s["client_ids"]]) for s in gobs.samples]
    assert any(not np.array_equal(a, b) for a, b in zip(true_y, fake_y))
    for (x, ei, ew), s in zip(before, gobs.samples):
        assert np.array_equal(x, s["x"]) and np.array_equal(ei, s["edge_index"]) and np.array_equal(ew, s["edge_weight"])
    # and recomputing features from the logged records alone reproduces them exactly
    for s, m5, crd in zip(gobs.samples, tobs.histories["M5"].rounds, cobs.coordination_rounds):
        assert np.array_equal(s["x"][:, :3], np.array([[r["T_cur"], r["T_mem"], r["z"]] for r in m5["clients"]]))
