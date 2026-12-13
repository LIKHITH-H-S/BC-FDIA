"""Phase P1 tests: model, client, FedAvg, FL engine, leakage, reproducibility, attack compatibility."""
import dataclasses
import hashlib
import json
import shutil
from collections import OrderedDict

import numpy as np
import pytest
import torch

from fdia.attacks.client_data import ClientRoundData
from fdia.data.preprocess import scale
from fdia.data.split import make_split
from fdia.eval.metrics import confusion_metrics
from fdia.fl.aggregation import AggregationError, AggregationInput, FedAvgAggregator
from fdia.fl.client import Client, LocalTrainer, TrainSettings
from fdia.fl.model import FDIAMLP, GlobalModel, build_model, flatten, state_sha256
from fdia.fl.runner import ExperimentRunner
from fdia.seeding import seed_plan
from conftest import ROOT, cfg_for

SETTINGS = TrainSettings(local_epochs=2, learning_rate=0.005, batch_size=16)


def runner(prepared, scenario="clean", **ov):
    return ExperimentRunner(cfg_for(scenario, **ov), ROOT, prepared)


def toy_data(n=128, seed=0, cid="c00", r=1):
    g = np.random.default_rng(seed)
    X = g.uniform(0, 1, size=(n, 15)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 1.0).astype(np.int8)          # learnable, deterministic rule
    return ClientRoundData(cid, r, X, y, n)


def state_of(*arrays):
    return OrderedDict((f"p{i}", torch.tensor(a, dtype=torch.float32)) for i, a in enumerate(arrays))


# ---------------------------------------------------------------- model (1-4)
def test_model_parameter_shapes():
    m = build_model(15, [32, 16], init_seed=1)
    shapes = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    assert shapes == {"net.0.weight": (32, 15), "net.0.bias": (32,), "net.2.weight": (16, 32), "net.2.bias": (16,),
                      "net.4.weight": (1, 16), "net.4.bias": (1,)}
    assert sum(p.numel() for p in m.parameters()) == 1057
    assert [type(l).__name__ for l in m.net] == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]


def test_model_output_shape_and_probabilities():
    m = build_model(15, [32, 16], init_seed=1)
    x = torch.rand(7, 15)
    assert m(x).shape == (7,)
    p = m.predict_proba(x)
    assert p.shape == (7,) and torch.all((p >= 0) & (p <= 1))


def test_forward_pass_is_finite():
    m = build_model(15, [32, 16], init_seed=2)
    assert torch.isfinite(m(torch.randn(64, 15) * 10)).all()


def test_loss_decreases_on_deterministic_fixture():
    m = build_model(15, [32, 16], init_seed=3)
    upd = LocalTrainer(TrainSettings(10, 0.005, 16)).train(m.state_dict(), m, toy_data(), train_seed=5, client_index=0)
    assert upd.local_loss_after < upd.local_loss_before - 0.05


# ---------------------------------------------------------------- client (5-8)
def test_client_receives_copy_and_does_not_mutate_global():
    gm = GlobalModel(build_model(15, [32, 16], init_seed=4))
    before = state_sha256(gm.state())
    params_before = [p.detach().clone() for p in gm.module.parameters()]
    sent = gm.state()
    c = Client("c00", 0, lambda r: toy_data(r=r), LocalTrainer(SETTINGS))
    upd = c.local_update(sent, gm.module, 1, train_seed=7)
    assert state_sha256(gm.state()) == before                                   # server model untouched
    assert all(torch.equal(a, b) for a, b in zip(params_before, gm.module.parameters()))
    assert state_sha256(sent) == before                                         # broadcast copy untouched
    assert all(upd.state[k].data_ptr() != v.data_ptr() for k, v in gm.module.state_dict().items())


def test_local_training_changes_parameters():
    gm = GlobalModel(build_model(15, [32, 16], init_seed=4))
    upd = LocalTrainer(SETTINGS).train(gm.state(), gm.module, toy_data(), train_seed=1, client_index=0)
    assert float(upd.delta.norm()) > 0
    assert torch.allclose(flatten(upd.state), flatten(gm.state()) + upd.delta, atol=1e-6)


@pytest.mark.parametrize("scenario", ["clean", "C_coordinated", "D_on_off"])
def test_n_k_equals_actual_dataset_size(prepared, scenario):
    run = runner(prepared, scenario, **{"fl.rounds": 2})
    gm = GlobalModel(build_model(15, [32, 16], init_seed=run.seeds.init))
    for c in run.clients:
        d = c.dataset(1)
        upd = c.local_update(gm.state(), gm.module, 1, run.seeds.train)
        assert upd.n_samples == d.n_samples == len(d.y) == len(d.X)


# ---------------------------------------------------------------- FedAvg (21-24 + policy)
def test_fedavg_equal_n_is_arithmetic_mean():
    a, b, c = state_of([1.0, 2.0]), state_of([3.0, 6.0]), state_of([5.0, 1.0])
    res = FedAvgAggregator().aggregate([AggregationInput("a", 10, a), AggregationInput("b", 10, b),
                                        AggregationInput("c", 10, c)])
    assert torch.allclose(res.state["p0"], torch.tensor([3.0, 3.0]))
    assert all(abs(w - 1 / 3) < 1e-12 for w in res.weights.values())


def test_fedavg_unequal_n_is_weighted_mean():
    a, b = state_of([[1.0, 0.0]], [2.0]), state_of([[5.0, 4.0]], [6.0])
    res = FedAvgAggregator().aggregate([AggregationInput("a", 30, a), AggregationInput("b", 10, b)])
    assert res.weights == {"a": 0.75, "b": 0.25}
    assert torch.allclose(res.state["p0"], torch.tensor([[2.0, 1.0]]))
    assert torch.allclose(res.state["p1"], torch.tensor([3.0]))


def test_fedavg_single_client_identity():
    a = state_of(np.random.default_rng(0).normal(size=(3, 4)))
    res = FedAvgAggregator().aggregate([AggregationInput("a", 7, a)])
    assert torch.equal(res.state["p0"], a["p0"]) and res.weights == {"a": 1.0}


def test_fedavg_rejects_shape_mismatch_and_bad_input():
    agg = FedAvgAggregator()
    with pytest.raises(AggregationError, match="shape mismatch"):
        agg.aggregate([AggregationInput("a", 1, state_of([1.0, 2.0])), AggregationInput("b", 1, state_of([1.0, 2.0, 3.0]))])
    with pytest.raises(AggregationError, match="parameter names"):
        agg.aggregate([AggregationInput("a", 1, state_of([1.0])),
                       AggregationInput("b", 1, OrderedDict(q0=torch.tensor([1.0])))])
    with pytest.raises(AggregationError, match="duplicate"):
        agg.aggregate([AggregationInput("a", 1, state_of([1.0])), AggregationInput("a", 1, state_of([1.0]))])
    with pytest.raises(AggregationError, match="non-finite"):
        agg.aggregate([AggregationInput("a", 1, state_of([float("nan")]))])
    with pytest.raises(AggregationError, match="n_samples"):
        agg.aggregate([AggregationInput("a", 0, state_of([1.0]))])


def test_fedavg_missing_client_follows_policy():
    ins = [AggregationInput("a", 10, state_of([1.0])), AggregationInput("b", 30, state_of([5.0]))]
    with pytest.raises(AggregationError, match="missing client"):
        FedAvgAggregator("error").aggregate(ins, expected_clients=["a", "b", "c"])
    res = FedAvgAggregator("renormalize").aggregate(ins, expected_clients=["a", "b", "c"])
    assert res.missing == ["c"] and res.weights == {"a": 0.25, "b": 0.75}
    assert torch.allclose(res.state["p0"], torch.tensor([4.0]))
    with pytest.raises(AggregationError, match="unexpected"):
        FedAvgAggregator().aggregate(ins, expected_clients=["a"])


def test_fedavg_is_independent_of_input_order():
    g = np.random.default_rng(1)
    ins = [AggregationInput(f"c{i}", int(g.integers(5, 50)), state_of(g.normal(size=(4, 3)))) for i in range(6)]
    r1 = FedAvgAggregator().aggregate(ins)
    r2 = FedAvgAggregator().aggregate(list(reversed(ins)))
    assert torch.equal(r1.state["p0"], r2.state["p0"])


def test_aggregator_receives_no_attack_or_trust_information():
    assert {f.name for f in dataclasses.fields(AggregationInput)} == {"client_id", "n_samples", "state"}


# ---------------------------------------------------------------- FL engine (9-13)
def test_one_round_fedavg_matches_manual_calculation(prepared):
    run = runner(prepared, "clean", **{"fl.rounds": 1, "partition.mode": "non_iid"})   # unequal n_k
    res = run.run(write=False)
    gm = GlobalModel(build_model(15, [32, 16], init_seed=run.seeds.init))
    ups = [c.local_update(gm.state(), gm.module, 1, run.seeds.train) for c in run.clients]
    n = np.array([u.n_samples for u in ups], dtype=np.float64)
    assert len(set(n)) > 1
    for k in res.final_state:
        manual = sum((nk / n.sum()) * u.state[k].double() for nk, u in zip(n, ups)).float()
        assert torch.allclose(res.final_state[k], manual, atol=1e-7)
    weights = {c["client_id"]: c["fedavg_weight"] for c in res.round_history[0]["clients"]}
    assert all(abs(weights[u.client_id] - u.n_samples / n.sum()) < 1e-12 for u in ups)


def test_multiple_rounds_chain_correctly(prepared):
    res = runner(prepared, "clean", **{"fl.rounds": 3}).run(write=False)
    h = res.round_history
    assert [x["round"] for x in h] == [1, 2, 3]
    assert all(h[i]["global_sha256_after"] == h[i + 1]["global_sha256_before"] for i in range(2))
    assert h[-1]["global_sha256_after"] == state_sha256(res.final_state)
    assert all(len(x["clients"]) == 10 and not x["missing_clients"] for x in h)


@pytest.mark.parametrize("k,per_client", [(5, 140), (10, 70), (20, 35)])
def test_k_configurations_and_iid_counts(prepared, k, per_client):
    run = runner(prepared, "clean", **{"fl.num_clients": k, "fl.rounds": 1})
    assert all(len(b.base_idx) == per_client for b in run.bases.values())
    assert sum(len(b.base_idx) for b in run.bases.values()) == 700
    res = run.run(write=False)
    assert len(res.round_history[0]["participants"]) == k
    n_k = {c["client_id"]: c["n_k"] for c in res.round_history[0]["clients"]}
    assert set(n_k.values()) == {per_client + int(0.5 * per_client + 0.5)}   # originals + labelled examples
    assert abs(sum(c["fedavg_weight"] for c in res.round_history[0]["clients"]) - 1) < 1e-12


def test_non_iid_partition_is_deterministic(prepared):
    a = runner(prepared, "clean", **{"partition.mode": "non_iid"})
    b = runner(prepared, "clean", **{"partition.mode": "non_iid"})
    c = runner(prepared, "clean", **{"partition.mode": "non_iid", "seeds.overrides.partition": 999})
    assert all(np.array_equal(a.partition[k], b.partition[k]) for k in a.partition)
    assert any(not np.array_equal(a.partition[k], c.partition[k]) for k in a.partition)
    sizes = sorted(len(v) for v in a.partition.values())
    assert sizes[0] != sizes[-1] and sum(sizes) == 700


# ---------------------------------------------------------------- leakage (14-15)
@pytest.mark.parametrize("scenario,ov", [("clean", {}), ("clean", {"partition.mode": "non_iid", "fl.num_clients": 20}),
                                         ("C_coordinated", {}), ("D_on_off", {})])
def test_no_validation_test_or_derived_record_reaches_clients(prepared, scenario, ov):
    run = runner(prepared, scenario, **{"fl.rounds": 3, **ov})
    train = set(prepared.split.train.tolist())
    assert all(set(b.base_idx.tolist()) <= train and set(b.example_source_idx.tolist()) <= train
               for b in run.bases.values())
    held = set()
    for es in prepared.eval_sets.values():                     # originals and derived copies
        held |= {row.tobytes() for row in scale(es.records[prepared.unique.feature_columns].to_numpy(float),
                                                prepared.ranges)}
    for c in run.clients:
        for r in (1, 2, 3):
            assert not ({row.tobytes() for row in c.dataset(r).X} & held)


# ---------------------------------------------------------------- reproducibility (16-18)
def _files(d):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name not in ("meta.json", "timings.json")}


def test_same_config_and_seed_is_identical(prepared, tmp_path):
    outs = []
    for _ in range(2):                                      # same location, wiped between runs
        run = runner(prepared, "clean", **{"fl.rounds": 3, "partition.mode": "non_iid",
                                          "run.output_dir": str(tmp_path / "out")})
        res = run.run(write=True)
        outs.append((res.run_id, state_sha256(res.final_state), _files(run.run_dir)))
        shutil.rmtree(tmp_path / "out")
    assert outs[0][0] == outs[1][0] and outs[0][1] == outs[1][1]
    assert outs[0][2] == outs[1][2]                         # every model, update, history and metric file
    assert any(k.startswith("updates/round_003/") for k in outs[0][2])


def test_changing_init_seed_changes_model(prepared):
    a = runner(prepared, "clean", **{"fl.rounds": 1})
    b = runner(prepared, "clean", **{"fl.rounds": 1, "seeds.overrides.init": 4242})
    ra, rb = a.run(write=False), b.run(write=False)
    assert ra.round_history[0]["global_sha256_before"] != rb.round_history[0]["global_sha256_before"]
    assert state_sha256(ra.final_state) != state_sha256(rb.final_state)
    assert all(np.array_equal(a.partition[k], b.partition[k]) for k in a.partition)   # data untouched
    assert a.run_id != b.run_id


def test_changing_partition_seed_keeps_split(prepared):
    a = runner(prepared, "clean")
    b = runner(prepared, "clean", **{"seeds.overrides.partition": 777})
    assert any(not np.array_equal(a.partition[k], b.partition[k]) for k in a.partition)
    sa, sb = seed_plan(a.cfg), seed_plan(b.cfg)
    assert make_split(1000, a.cfg.split, sa.split).digest() == make_split(1000, b.cfg.split, sb.split).digest()
    assert (sa.init, sa.train) == (sb.init, sb.train)


def test_output_location_does_not_change_run_identity(prepared, tmp_path):
    a = runner(prepared, "clean", **{"run.output_dir": str(tmp_path / "x")})
    b = runner(prepared, "clean", **{"run.output_dir": str(tmp_path / "y")})
    assert a.run_id == b.run_id


@pytest.mark.parametrize("ov", [{"fl.learning_rate": 0.001}, {"fl.batch_size": 32}, {"fl.local_epochs": 3},
                                {"fl.rounds": 20}, {"partition.dirichlet_beta": 0.3, "partition.mode": "non_iid"},
                                {"fl.num_clients": 20}, {"seeds.overrides.train": 1}])
def test_result_affecting_parameters_change_run_identity(prepared, ov):
    assert runner(prepared, "clean").run_id != runner(prepared, "clean", **ov).run_id


# ---------------------------------------------------------------- compatibility (19-20)
def test_p0_clean_datasets_feed_the_trainer(prepared):
    run = runner(prepared, "clean", **{"fl.rounds": 1})
    gm = GlobalModel(build_model(15, [32, 16], init_seed=1))
    for c in run.clients[:3]:
        d = c.dataset(1)
        assert isinstance(d, ClientRoundData) and d.X.dtype == np.float32
        assert c.local_update(gm.state(), gm.module, 1, 0).n_samples == d.n_samples


@pytest.mark.parametrize("scenario", ["C_coordinated", "E_stealthy", "F_majority"])
def test_p0_poisoned_datasets_feed_the_same_trainer(prepared, scenario):
    run = runner(prepared, scenario, **{"fl.rounds": 1})
    clean = runner(prepared, "clean", **{"fl.rounds": 1})
    res = run.run(write=False)
    assert len(res.round_history) == 1 and np.isfinite(res.round_history[0]["global_train_loss"])
    n_att = {c["client_id"]: c["n_k"] for c in res.round_history[0]["clients"]}
    n_cln = {c.client_id: c.dataset(1).n_samples for c in clean.clients}
    assert n_att == n_cln                                   # replacement mode: no n_k gain
    assert type(run.clients[0]._trainer) is LocalTrainer


# ---------------------------------------------------------------- metrics & outputs
def test_confusion_metrics_known_values_and_undefined_as_none():
    m = confusion_metrics(np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 0, 1, 1, 0]))
    assert m["confusion"] == {"tp": 2, "tn": 2, "fp": 1, "fn": 1}
    assert m["precision"] == m["recall"] == m["specificity"] == pytest.approx(2 / 3)
    assert m["mcc"] == pytest.approx(1 / 3)
    only_neg = confusion_metrics(np.zeros(4), np.zeros(4))
    assert only_neg["recall"] is None and only_neg["precision"] is None and only_neg["mcc"] is None
    assert only_neg["specificity"] == 1.0


def test_p1_outputs_are_labelled_and_contain_no_detection_components(prepared, tmp_path):
    run = runner(prepared, "clean", **{"fl.rounds": 2, "run.output_dir": str(tmp_path)})
    run.run(write=True)
    d = run.run_dir
    meta = json.loads((d / "meta.json").read_text())
    assert meta["method"] == "M1" and meta["components"] == {"aggregation": "fedavg", "trust": False,
                                                             "coordination": False, "gnn": False, "blockchain": False}
    for name in ("validation", "test"):
        m = json.loads((d / f"metrics/{name}.json").read_text())
        assert m["metric_family"] == "clean_classifier_metrics"
        assert set(m["scopes"]) == {"original", "derived_attack", "full", "balanced"}
        assert m["scopes"]["original"]["recall"] is None                       # originals are all clean
        assert "attack_success_rate" not in json.dumps(m)
    hist = json.loads((d / "round_history.json").read_text())
    upd = torch.load(d / hist["rounds"][0]["clients"][0]["update_file"])
    assert upd["delta"].shape == (1057,) and upd["round"] == 1
    model = torch.load(d / "models/global_round_002.pt")["state_dict"]
    assert state_sha256(model) == hist["rounds"][1]["global_sha256_after"]
    assert (d / "models/global_round_000.pt").exists()
    for c in hist["rounds"][0]["clients"]:
        assert {"n_k", "local_loss_before", "local_loss_after", "local_epochs", "update_norm", "model_norm",
                "parameter_count", "fedavg_weight", "update_sha256"} <= set(c)


def test_fl_engine_has_no_trust_gnn_ledger_or_ground_truth_dependencies():
    import ast
    for f in (ROOT / "src/fdia/fl").glob("*.py"):
        if f.name == "runner.py":          # the runner writes ground truth for evaluation only
            continue
        mods = {n.module or "" for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.ImportFrom)}
        bad = [m for m in mods if any(x in m for x in ("trust", "gnn", "ledger", "coordination", "ground_truth", "plan"))]
        assert not bad, (f.name, bad)
