"""The multi-run experiment matrix: dimensions, ids, resume, validation and aggregate statistics.

The real four methods are expensive, so the tests that need a completed run reuse the stored smoke
artifact and the rest drive the pure functions directly. Nothing here mocks a metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fdia.pipeline import p17_matrix as M
from fdia.pipeline.p17_eval4 import METHODS

ROOT = Path(__file__).resolve().parents[1]
SMOKE_ID = "B_independent_f20_K10_iid_s100"       # the step-7 smoke cell, still on disk


@pytest.fixture(scope="module")
def smoke_run():
    p = ROOT / M.OUT_DIR / "runs" / f"{SMOKE_ID}.json"
    if not p.exists():
        pytest.skip("the smoke configuration has not been run")
    return json.loads(p.read_text())


# ---------------------------------------------------------------- ids and dimensions
def test_the_experiment_id_is_deterministic_and_carries_the_configuration():
    c = M.Cell("E_stealthy", 0.30, 20, "non_iid", 101)
    assert c.experiment_id == "E_stealthy_f30_K20_non_iid_s101"
    assert M.Cell("E_stealthy", 0.30, 20, "non_iid", 101).experiment_id == c.experiment_id
    assert M.Cell("A_single", None, 5, "iid", 100).experiment_id == "A_single_pinned_K5_iid_s100"
    # every dimension changes the id, so two configurations can never share a file
    ids = {M.Cell(s, f, k, p, sd).experiment_id
           for s in ("E_stealthy", "D_on_off") for f in (0.2, 0.3) for k in (5, 10)
           for p in M.PARTITIONS for sd in M.SEEDS}
    assert len(ids) == 2 * 2 * 2 * 2 * 3


def test_the_matrix_generates_the_declared_dimensions():
    spec = M.MatrixSpec()
    cells = spec.cells()
    assert len(cells) == len(set(c.experiment_id for c in cells)), "duplicate configurations"
    swept = [c for c in cells if c.scenario in M.FRACTION_SCENARIOS]
    pinned = [c for c in cells if c.scenario in M.PINNED_SCENARIOS]
    per_cell = len(M.CLIENT_COUNTS) * len(M.PARTITIONS) * len(M.SEEDS)
    fixed = [c for c in cells if c.scenario in M.FIXED_FRACTION_SCENARIOS]
    assert len(swept) == len(M.FRACTION_SCENARIOS) * len(M.FRACTIONS) * per_cell
    assert len(pinned) == len(M.PINNED_SCENARIOS) * per_cell
    assert len(fixed) == len(M.FIXED_FRACTION_SCENARIOS) * per_cell
    assert len(cells) == 312
    assert spec.as_dict()["configurations"] == 312
    assert spec.as_dict()["method_runs"] == 312 * 4


def test_a_scenario_that_pins_its_attacker_count_is_not_swept_over_fractions():
    """Sweeping a fraction over a pinned scenario would produce identical runs counted as three points."""
    from fdia.config import load_config, resolve_num_attackers
    base = load_config(ROOT / "config/default.yaml")
    for scenario, pinned in M.PINNED_ATTACKERS.items():
        cells = [c for c in M.MatrixSpec().cells() if c.scenario == scenario]
        assert {c.fraction for c in cells} == {None}, scenario
        # the scenario's own definition pins the count, and a swept fraction changes nothing
        cfg = load_config(ROOT / "config/default.yaml",
                          overlays=[ROOT / f"config/scenarios/{scenario}.yaml"],
                          overrides={"attack.attacker_fraction": 0.4})
        assert cfg.attack.num_attackers == pinned, scenario
        assert resolve_num_attackers(cfg.attack, 10) == pinned
        assert resolve_num_attackers(cfg.attack, 20) == pinned
    for scenario in M.FRACTION_SCENARIOS:
        cells = [c for c in M.MatrixSpec().cells() if c.scenario == scenario]
        assert {c.fraction for c in cells} == set(M.FRACTIONS), scenario


def test_the_scenarios_are_the_projects_own_canonical_ones():
    for s in M.FRACTION_SCENARIOS + M.PINNED_SCENARIOS:
        assert (ROOT / f"config/scenarios/{s}.yaml").exists(), s


def test_a_client_count_outside_the_projects_list_is_recorded_as_an_override():
    d = M.MatrixSpec().as_dict()
    assert d["client_counts_requiring_an_override"] == [15]
    assert 15 not in M.CANONICAL_CLIENT_COUNTS


# ---------------------------------------------------------------- smoke mode
def test_the_smoke_spec_is_one_configuration_on_the_same_code_path():
    spec = M.MatrixSpec.smoke_spec()
    cells = spec.cells()
    assert len(cells) == 1 and spec.smoke is True
    # it runs the same functions as the full matrix; the runner never branches on `smoke`
    import inspect
    src = inspect.getsource(M.run_matrix)
    assert "spec.smoke" not in src and "if smoke" not in src


def test_the_smoke_run_executed_the_four_real_methods(smoke_run):
    assert sorted(smoke_run["methods"]) == sorted(METHODS)
    assert smoke_run["complete"] is True and smoke_run["comparability"]["valid"] is True
    for name, res in smoke_run["methods"].items():
        assert res["rule"] == METHODS[name]["rule"]
        b = res["test"]["scopes"]["balanced"]
        assert 0.0 < b["f1"] < 1.0 and b["records"] == 300
        assert sum(b["confusion"].values()) == b["records"]


# ---------------------------------------------------------------- resume and checkpointing
def test_a_completed_run_is_detected_and_a_partial_one_is_not(tmp_path):
    d = tmp_path / "runs"
    d.mkdir()
    M._write_atomic(d / "done.json", {"schema": M.SCHEMA, "experiment_id": "done", "complete": True})
    M._write_atomic(d / "unfinished.json", {"schema": M.SCHEMA, "experiment_id": "unfinished",
                                            "complete": False})
    (d / "truncated.json").write_text('{"schema": "fdia-p17-matrix-v1", "experiment_id": "trunc"')
    M._write_atomic(d / "wrong_schema.json", {"schema": "other", "experiment_id": "x", "complete": True})
    assert M.completed(d) == {"done"}


def test_the_write_is_atomic_and_leaves_no_partial_file(tmp_path):
    target = tmp_path / "a" / "b.json"
    M._write_atomic(target, {"schema": M.SCHEMA, "experiment_id": "x", "complete": True})
    assert json.loads(target.read_text())["experiment_id"] == "x"
    assert list(tmp_path.glob("**/*.partial")) == []


def test_resuming_skips_a_completed_configuration_without_rerunning_it(monkeypatch, tmp_path):
    calls = []

    def fake_cell(root, cell):
        calls.append(cell.experiment_id)
        return {"schema": M.SCHEMA, **cell.as_dict(), "complete": True, "methods": {},
                "comparability": {"valid": True, "problems": [], "test_record_counts": {}},
                "aggregation_validation": {}, "protocol": {}}

    monkeypatch.setattr(M, "run_cell", fake_cell)
    monkeypatch.setattr(M, "collect", lambda root, spec, skipped=None: {"runs": [], "skipped": skipped})
    spec = M.MatrixSpec(scenarios=("E_stealthy",), fractions=(0.2,), client_counts=(10,),
                        partitions=("iid",), seeds=(100, 101))
    out = tmp_path
    M.run_matrix(out, spec, resume=True, write=True)
    assert len(calls) == 2
    M.run_matrix(out, spec, resume=True, write=True)
    assert len(calls) == 2, "a completed configuration was run again"
    M.run_matrix(out, spec, resume=False, write=True)
    assert len(calls) == 4, "resume=False should rerun everything"


def test_collecting_refuses_duplicate_experiment_ids(tmp_path, monkeypatch):
    run_dir = tmp_path / M.OUT_DIR / "runs"
    run_dir.mkdir(parents=True)
    for name in ("a.json", "b.json"):
        M._write_atomic(run_dir / name, {"schema": M.SCHEMA, "experiment_id": "same", "complete": True,
                                         "methods": {}, "scenario": "E_stealthy",
                                         "attacker_fraction": 0.2, "client_count": 10,
                                         "partition": "iid", "seed": 100})
    with pytest.raises(AssertionError, match="duplicate"):
        M.collect(tmp_path, M.MatrixSpec.smoke_spec())


# ---------------------------------------------------------------- validation checks
def test_the_aggregation_validation_records_the_rule_each_method_used(smoke_run):
    v = smoke_run["aggregation_validation"]
    assert sorted(v) == ["fedavg", "fedavg_trust", "proposed"]
    for name in v:
        assert v[name]["sum_alpha_is_one"] is True
        assert abs(v[name]["sum_alpha"] - 1.0) <= 1e-9
        assert v[name]["rule"] == METHODS[name]["rule"]
    assert v["proposed"]["uses_probability"] is True
    assert v["proposed"]["max_difference_from_trust_only_weights"] > 1e-6, \
        "the Proposed weights are indistinguishable from the trust-only weights"
    assert v["fedavg"]["weights_differ_from_trust_only"] is True


def test_the_comparability_check_fails_loudly_on_a_mismatch():
    cell = M.Cell("E_stealthy", 0.2, 10, "iid", 100)
    scopes = {s: {"records": 10} for s in ("original", "derived_attack", "full", "balanced")}
    # the digest and the attacker identity are part of the contract now, so the fixture carries them
    ok = {n: {"test": {"scopes": scopes}, "federated": n != "centralized",
              "test_set_sha256": "a" * 64, "attacker_ids": ["c01"],
              "scenario": "E_stealthy", "partition": "iid", "seed": 100, "client_count": 10,
              "fraction": 0.2} for n in METHODS}
    assert M.comparability(cell, ok)["valid"] is True

    missing = {k: v for k, v in ok.items() if k != "fedavg"}
    assert M.comparability(cell, missing)["valid"] is False

    wrong_counts = {n: json.loads(json.dumps(v)) for n, v in ok.items()}
    wrong_counts["proposed"]["test"]["scopes"]["balanced"]["records"] = 11
    r = M.comparability(cell, wrong_counts)
    assert r["valid"] is False and "test record counts differ" in r["problems"][0]

    wrong_seed = {n: json.loads(json.dumps(v)) for n, v in ok.items()}
    wrong_seed["fedavg_trust"]["seed"] = 999
    assert M.comparability(cell, wrong_seed)["valid"] is False


def test_an_invalid_experiment_stops_the_matrix_rather_than_being_dropped(monkeypatch, tmp_path):
    def bad_cell(root, cell):
        return {"schema": M.SCHEMA, **cell.as_dict(), "complete": False, "methods": {},
                "comparability": {"valid": False, "problems": ["methods present: ['fedavg']"],
                                  "test_record_counts": {}},
                "aggregation_validation": {}, "protocol": {}}

    monkeypatch.setattr(M, "run_cell", bad_cell)
    spec = M.MatrixSpec(scenarios=("E_stealthy",), fractions=(0.2,), client_counts=(10,),
                        partitions=("iid",), seeds=(100,))
    with pytest.raises(RuntimeError, match="not comparable"):
        M.run_matrix(tmp_path, spec, resume=False, write=True)
    # the invalid record is still on disk, and is not counted as completed
    assert M.completed(tmp_path / M.OUT_DIR / "runs") == set()


def test_all_four_methods_describe_the_same_configuration(smoke_run):
    p = smoke_run["protocol"]
    assert (p["train"], p["validation"], p["test"]) == (700, 150, 150)
    assert p["clients"] == smoke_run["client_count"] == 10
    assert p["scenario"] == smoke_run["scenario"]
    assert p["seed"] == smoke_run["seed"]
    counts = smoke_run["comparability"]["test_record_counts"]
    assert len({json.dumps(c, sort_keys=True) for c in counts.values()}) == 1


# ---------------------------------------------------------------- results and aggregate
def test_every_scope_and_confusion_matrix_is_preserved(smoke_run):
    for name, res in smoke_run["methods"].items():
        scopes = res["test"]["scopes"]
        assert sorted(scopes) == ["balanced", "derived_attack", "full", "original"]
        for s, v in scopes.items():
            for metric in ("accuracy", "precision", "recall", "f1", "confusion"):
                assert metric in v, (name, s, metric)
            assert sorted(v["confusion"]) == ["fn", "fp", "tn", "tp"]


def test_the_thirty_round_history_is_preserved_per_federated_method(smoke_run):
    for name in ("fedavg", "fedavg_trust", "proposed"):
        rounds = smoke_run["methods"][name]["rounds"]
        assert len(rounds) == 30
        for r in rounds:
            assert r["method"] == name
            assert set(r["validation"]) >= {"loss", "accuracy"}


def test_the_proposed_run_keeps_the_per_client_detail_and_the_graph(smoke_run):
    prop = smoke_run["methods"]["proposed"]
    rows = prop["clients_last_round"]
    assert len(rows) == 10
    for r in rows:
        assert set(r) >= {"client_id", "T", "p_malicious", "S_k", "alpha_k"}
        assert r["S_k"] == pytest.approx(r["T"] * (1.0 - r["p_malicious"]), abs=1e-9)
    assert sum(r["alpha_k"] for r in rows) == pytest.approx(1.0, abs=1e-9)
    g = prop.get("graph_last_round")
    assert g and g["similarity_source"] == "rolling_5_round" and g["min_similarity"] == 0.30


def test_the_gnn_metrics_appear_only_under_proposed(smoke_run):
    assert smoke_run["methods"]["proposed"]["gnn_client_level"]["level"] == "client"
    assert smoke_run["methods"]["proposed"]["gnn_client_level"]["unit"] == "client-round"
    for other in ("centralized", "fedavg", "fedavg_trust"):
        assert "gnn_client_level" not in smoke_run["methods"][other]


def test_no_model_binary_is_embedded_in_the_result(smoke_run):
    blob = json.dumps(smoke_run)
    assert "state_dict" not in blob and "model.pt" not in blob
    for res in smoke_run["methods"].values():
        h = res.get("global_sha256")
        assert h is None or (isinstance(h, str) and len(h) == 64)     # referenced by hash, not embedded


def test_the_aggregate_computes_means_and_standard_deviations_across_seeds():
    runs = []
    for seed, f1 in ((100, 0.70), (101, 0.74), (102, 0.78)):
        runs.append({"experiment_id": f"E_stealthy_f20_K10_iid_s{seed}", "scenario": "E_stealthy",
                     "attacker_fraction": 0.2, "client_count": 10, "partition": "iid", "seed": seed,
                     "methods": {"fedavg": {"test": {"scopes": {"balanced": {
                         "accuracy": f1, "precision": f1, "recall": f1, "f1": f1}}}}}})
    agg = M.aggregate({"runs": runs})["all_configurations"]
    row = agg["record_level"][0]
    assert row["method"] == "fedavg" and row["seeds"] == [100, 101, 102]
    assert row["f1"]["n"] == 3
    assert row["f1"]["mean"] == pytest.approx(0.74)
    assert row["f1"]["std"] == pytest.approx(np.std([0.70, 0.74, 0.78], ddof=1))
    assert [r["seed"] for r in row["raw_seed_results"]] == [100, 101, 102]     # raw results kept
    assert "confusion" not in json.dumps(row), "confusion matrices must not be averaged"


def test_the_aggregate_keeps_the_gnn_statistics_separate(smoke_run):
    doc = json.loads((ROOT / M.OUT_DIR / "aggregate_results.json").read_text())
    agg = doc["all_configurations"]
    assert agg["record_level"] and agg["gnn_client_level"]
    ids = {r["method"] for r in agg["gnn_client_level"]}
    assert ids == {"proposed"}
    g = agg["gnn_client_level"][0]
    assert g["level"] == "client" and g["unit"] == "client-round"
    for metric in ("accuracy", "precision", "recall", "f1"):
        assert set(g[metric]) == {"n", "mean", "std"}
    assert "no method is ranked" in doc["note"]


def test_the_single_seed_standard_deviation_is_zero_not_none():
    agg = M.aggregate({"runs": [{"experiment_id": "x", "scenario": "s", "attacker_fraction": 0.2,
                                 "client_count": 10, "partition": "iid", "seed": 100,
                                 "methods": {"fedavg": {"test": {"scopes": {"balanced": {
                                     "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}}}}}}]})
    assert agg["all_configurations"]["record_level"][0]["f1"] == {"n": 1, "mean": 0.5, "std": 0.0}


def test_the_matrix_outputs_are_not_in_the_frozen_manifest():
    man = json.loads((ROOT / "results/p8/frozen_manifest.json").read_text())
    assert not [k for k in man["files"] if k.startswith("results/p17/")]


# ---------------------------------------------------------------- step 7B: the finalized matrix
F_MAJORITY_ID = "F_majority_f60_K15_iid_s100"


@pytest.fixture(scope="module")
def majority_run():
    p = ROOT / M.OUT_DIR / "runs" / f"{F_MAJORITY_ID}.json"
    if not p.exists():
        pytest.skip("the F_majority smoke configuration has not been run")
    return json.loads(p.read_text())


def test_the_final_matrix_has_three_hundred_and_twelve_configurations():
    spec = M.MatrixSpec()
    cells = spec.cells()
    d = spec.as_dict(ROOT)
    assert d["scenario_fraction_cells"] == 13
    assert len(cells) == d["configurations"] == 312
    assert d["method_runs"] == 1248 == 312 * 4
    assert 13 * len(M.CLIENT_COUNTS) * len(M.PARTITIONS) * len(M.SEEDS) == 312


def test_the_thirteen_scenario_cells_break_down_as_specified():
    cells = M.MatrixSpec().cells()
    by_scenario = {}
    for c in cells:
        by_scenario.setdefault(c.scenario, set()).add(c.fraction)
    assert {s: sorted(f for f in v if f is not None) or [None] for s, v in sorted(by_scenario.items())} == {
        "A_single": [None], "B_independent": [0.20, 0.30, 0.40], "C_coordinated": [None],
        "C_sub": [None], "D_on_off": [0.20, 0.30, 0.40], "E_stealthy": [0.20, 0.30, 0.40],
        "F_majority": [0.60]}
    swept = sum(len(v) for s, v in by_scenario.items() if s in M.FRACTION_SCENARIOS)
    assert swept == 9
    assert len(M.PINNED_SCENARIOS) == 3 and len(M.FIXED_FRACTION_SCENARIOS) == 1


def test_f_majority_appears_once_per_client_count_partition_and_seed():
    cells = [c for c in M.MatrixSpec().cells() if c.scenario == "F_majority"]
    assert len(cells) == len(M.CLIENT_COUNTS) * len(M.PARTITIONS) * len(M.SEEDS) == 24
    keys = [(c.client_count, c.partition, c.seed) for c in cells]
    assert len(set(keys)) == len(keys)
    assert {c.fraction for c in cells} == {0.60}


def test_f_majority_declares_that_its_fraction_applies():
    c = next(x for x in M.MatrixSpec().cells() if x.scenario == "F_majority")
    d = c.as_dict(ROOT)
    assert d["attacker_fraction"] == 0.60
    assert d["fraction_applies"] is True and d["fixed_fraction_scenario"] is True
    assert d["attacker_count_pinned"] is None
    # and its canonical definition is the source of the 0.60
    from fdia.config import load_config
    cfg = load_config(ROOT / "config/default.yaml",
                      overlays=[ROOT / "config/scenarios/F_majority.yaml"])
    assert cfg.attack.attacker_fraction == pytest.approx(0.60)
    assert M.FIXED_FRACTION_SCENARIOS["F_majority"] == pytest.approx(cfg.attack.attacker_fraction)


def test_the_pinned_scenarios_still_declare_that_the_fraction_does_not_apply():
    for scenario in M.PINNED_SCENARIOS:
        c = next(x for x in M.MatrixSpec().cells() if x.scenario == scenario)
        d = c.as_dict(ROOT)
        assert d["fraction_applies"] is False and d["attacker_fraction"] is None
        assert d["attacker_count_pinned"] == M.PINNED_ATTACKERS[scenario]
        assert d["fixed_fraction_scenario"] is False
        assert "_pinned_" in d["experiment_id"]


def test_every_experiment_id_is_unique_and_names_its_fraction_handling():
    cells = M.MatrixSpec().cells()
    ids = [c.experiment_id for c in cells]
    assert len(set(ids)) == len(ids) == 312
    for c in cells:
        if c.fraction is None:
            assert f"{c.scenario}_pinned_" in c.experiment_id
        else:
            assert f"_f{int(round(c.fraction * 100)):02d}_" in c.experiment_id


def test_fifteen_clients_remain_supported_through_an_explicit_override():
    assert 15 in M.CLIENT_COUNTS
    d = M.MatrixSpec().as_dict(ROOT)
    assert d["client_count_override"]["counts"] == [15]
    assert d["client_count_override"]["setting"] == "partition.allowed_num_clients"
    from fdia.config import load_config
    with pytest.raises(Exception):                            # not admitted without the override
        load_config(ROOT / "config/default.yaml", overrides={"fl.num_clients": 15})
    cfg = load_config(ROOT / "config/default.yaml",
                      overrides={"fl.num_clients": 15,
                                 "partition.allowed_num_clients": [5, 10, 15, 20]})
    assert cfg.fl.num_clients == 15


def test_the_attacker_majority_cells_are_flagged_and_counted():
    cells = M.MatrixSpec().cells()
    flagged = [c for c in cells if c.degeneracy(ROOT)[0]]
    assert len(flagged) == 36
    by = {}
    for c in flagged:
        by.setdefault(c.scenario, set()).add(c.client_count)
    assert by == {"F_majority": {5, 10, 15, 20}, "C_coordinated": {5}, "C_sub": {5}}
    for c in flagged:
        assert c.attackers(ROOT) > c.client_count / 2
        assert c.degeneracy(ROOT)[1] == "attacker_majority"
    for c in cells:
        if c not in flagged:
            assert c.attackers(ROOT) <= c.client_count / 2, c.experiment_id


def test_the_degeneracy_flag_changes_nothing_about_the_experiment():
    """It is metadata: the same cell produces the same configuration either way."""
    import inspect
    src = inspect.getsource(M.run_cell)
    assert "degenerate" not in src, "the runner branches on the degeneracy flag"
    assert "attacker_majority" not in src
    agg = inspect.getsource(M.aggregate)
    assert "degenerate_configuration" in agg                  # only the reporting separates them


def test_a_degenerate_run_stays_in_the_raw_results(majority_run):
    assert majority_run["degenerate_configuration"] is True
    assert majority_run["degenerate_reason"] == "attacker_majority"
    assert majority_run["complete"] is True
    assert majority_run["attacker_count"] == 9 and majority_run["client_count"] == 15
    assert majority_run["config_overrides"]["partition.allowed_num_clients"] == [5, 10, 15, 20]
    doc = json.loads((ROOT / M.OUT_DIR / "matrix_results.json").read_text())
    assert F_MAJORITY_ID in [r["experiment_id"] for r in doc["runs"]]
    assert sorted(majority_run["methods"]) == sorted(METHODS)   # not silently dropped


def test_the_primary_aggregate_excludes_only_flagged_runs_and_says_how_many():
    runs = [
        {"experiment_id": "ok1", "scenario": "E_stealthy", "attacker_fraction": 0.2, "client_count": 10,
         "partition": "iid", "seed": 100, "degenerate_configuration": False,
         "methods": {"fedavg": {"test": {"scopes": {"balanced": {
             "accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1": 0.8}}}}}},
        {"experiment_id": "ok2", "scenario": "E_stealthy", "attacker_fraction": 0.2, "client_count": 10,
         "partition": "iid", "seed": 101, "degenerate_configuration": False,
         "methods": {"fedavg": {"test": {"scopes": {"balanced": {
             "accuracy": 0.7, "precision": 0.7, "recall": 0.7, "f1": 0.7}}}}}},
        {"experiment_id": "bad", "scenario": "F_majority", "attacker_fraction": 0.6, "client_count": 5,
         "partition": "iid", "seed": 100, "degenerate_configuration": True,
         "degenerate_reason": "attacker_majority",
         "methods": {"fedavg": {"test": {"scopes": {"balanced": {
             "accuracy": 0.3, "precision": 0.3, "recall": 0.3, "f1": 0.3}}}}}},
    ]
    a = M.aggregate({"runs": runs})
    assert a["all_configurations"]["configurations"] == 3
    assert a["primary_configurations"]["configurations"] == 2
    assert a["primary_configurations"]["excluded_degenerate_configurations"] == 1
    assert a["primary_configurations"]["excluded_experiment_ids"] == ["bad"]
    # the primary mean is over the two non-degenerate seeds only
    assert a["primary_configurations"]["record_level"][0]["f1"]["mean"] == pytest.approx(0.75)
    assert a["all_configurations"]["record_level"][0]["raw_seed_results"]      # raw results kept
    # and the degenerate run is in its own block, not lost
    stress = a["degenerate_stress_results"]
    assert stress["configurations"] == 1 and stress["included_experiment_ids"] == ["bad"]
    assert stress["reasons"] == ["attacker_majority"]
    assert stress["record_level"][0]["f1"]["mean"] == pytest.approx(0.3)
    assert "no method is ranked" in a["note"]


def test_the_stored_aggregate_carries_all_three_blocks():
    a = json.loads((ROOT / M.OUT_DIR / "aggregate_results.json").read_text())
    for block in ("all_configurations", "primary_configurations", "degenerate_stress_results"):
        assert block in a, block
        assert "record_level" in a[block] and "configurations" in a[block]
    assert a["degeneracy_rule"]["condition"] == "attacker_count > client_count / 2"


def test_the_matrix_config_artifact_states_the_final_design():
    c = json.loads((ROOT / M.OUT_DIR / "matrix_config.json").read_text())
    assert c["configurations"] == 312 and c["method_runs"] == 1248
    assert c["scenario_fraction_cells"] == 13
    assert c["dimensions"]["client_counts"] == [5, 10, 15, 20]
    assert c["dimensions"]["partitions"] == ["iid", "non_iid"]
    assert c["dimensions"]["seeds"] == [100, 101, 102]
    assert c["scenario_mapping"]["fixed_fraction"] == {"F_majority": 0.60}
    assert c["scenario_mapping"]["attacker_count_pinned"] == M.PINNED_ATTACKERS
    assert c["client_count_override"]["counts"] == [15]
    assert c["degeneracy_rule"]["reason"] == "attacker_majority"
    assert c["degenerate_configurations"]["count"] == 36
    assert c["degenerate_configurations"]["primary_configurations"] == 276
    # The contract is that the artifact states the FINAL design above, whatever this invocation ran,
    # and names the executed subset separately. Step 7 asserted a strict subset because only a smoke
    # cell had run; now that the full matrix has been executed the subset is the whole design, so the
    # assertion is on the relationship itself rather than on the subset being smaller.
    ex = c["executed_this_invocation"]
    assert ex["configurations"] <= c["configurations"]
    assert ex["method_runs"] <= c["method_runs"]
    assert set(ex["dimensions"]["scenarios"]) <= set(c["dimensions"]["scenarios"])
    assert set(ex["dimensions"]["client_counts"]) <= set(c["dimensions"]["client_counts"])
    assert set(ex["dimensions"]["seeds"]) <= set(c["dimensions"]["seeds"])
    assert "resume" in ex and "limit" in ex


def test_the_smoke_configuration_exercises_the_final_logic():
    spec = M.MatrixSpec.smoke_spec()
    cells = spec.cells()
    assert len(cells) == 1
    c = cells[0]
    assert c.scenario == "F_majority" and c.fraction == 0.60      # fixed-fraction handling
    assert c.client_count == 15                                   # the override
    assert c.degeneracy(ROOT)[0] is True                          # and the degeneracy flag
    assert c.experiment_id == F_MAJORITY_ID


# ---------------------------------------------------------------- step 8: artifact completeness
AUDIT_IDS = ("A_single_pinned_K10_iid_s100", "B_independent_f20_K10_iid_s100",
             "E_stealthy_f30_K10_non_iid_s100", "F_majority_f60_K15_iid_s100")


@pytest.fixture(scope="module")
def audit_runs():
    runs = []
    for eid in AUDIT_IDS:
        p = ROOT / M.OUT_DIR / "runs" / f"{eid}.json"
        if p.exists():
            runs.append(json.loads(p.read_text()))
    if not runs:
        pytest.skip("no audit configurations have been run")
    return runs


def test_the_run_artifact_persists_every_field_the_analysis_needs(audit_runs):
    required = ("schema", "experiment_id", "scenario", "attacker_fraction", "fraction_applies",
                "fixed_fraction_scenario", "attacker_count_pinned", "client_count", "partition", "seed",
                "attacker_count", "attacker_ids", "degenerate_configuration", "degenerate_reason",
                "protocol", "config_overrides", "test_set_sha256", "methods",
                "aggregation_validation", "comparability", "complete")
    for run in audit_runs:
        missing = [f for f in required if f not in run]
        assert not missing, (run["experiment_id"], missing)
        assert run["schema"] == M.SCHEMA
        assert sorted(run["methods"]) == sorted(METHODS)
        for name, res in run["methods"].items():
            for f in ("method", "label", "rule", "global_sha256", "test_set_sha256", "test",
                      "ledger", "ledger_note"):
                assert f in res, (name, f)
            for scope, v in res["test"]["scopes"].items():
                for metric in ("accuracy", "precision", "recall", "f1", "confusion", "records"):
                    assert metric in v, (name, scope, metric)
                assert sorted(v["confusion"]) == ["fn", "fp", "tn", "tp"]


def test_the_attacker_identity_is_persisted_and_consistent(audit_runs):
    for run in audit_runs:
        ids = run["attacker_ids"]
        assert isinstance(ids, list) and len(ids) == run["attacker_count"] >= 1
        assert len(set(ids)) == len(ids)
        assert run["attacker_ids_identical_across_methods"] is True
        # the count matches what the project's own resolution gives for this configuration
        cell = M.Cell(run["scenario"], run["attacker_fraction"], run["client_count"],
                      run["partition"], run["seed"])
        assert run["attacker_count"] == cell.attackers(ROOT)


def test_one_held_out_test_set_is_proved_rather_than_assumed(audit_runs):
    for run in audit_runs:
        digests = {m: res["test_set_sha256"] for m, res in run["methods"].items()}
        assert len(set(digests.values())) == 1, digests
        assert run["test_set_sha256"] == next(iter(digests.values()))
        assert len(run["test_set_sha256"]) == 64
    # the split is fixed, so every configuration shares the same held-out records
    assert len({r["test_set_sha256"] for r in audit_runs}) == 1


def test_a_differing_test_digest_is_caught_as_a_comparability_problem():
    cell = M.Cell("E_stealthy", 0.2, 10, "iid", 100)
    scopes = {s: {"records": 10} for s in ("original", "derived_attack", "full", "balanced")}
    base = {n: {"test": {"scopes": scopes}, "test_set_sha256": "a" * 64, "attacker_ids": ["c01"],
                "federated": n != "centralized", "scenario": "E_stealthy", "partition": "iid",
                "seed": 100, "client_count": 10, "fraction": 0.2} for n in METHODS}
    assert M.comparability(cell, base)["valid"] is True

    differing = {n: dict(v) for n, v in base.items()}
    differing["proposed"] = {**base["proposed"], "test_set_sha256": "b" * 64}
    r = M.comparability(cell, differing)
    assert r["valid"] is False and "different test records" in r["problems"][0]

    absent = {n: {k: v for k, v in val.items() if k != "test_set_sha256"}
              for n, val in base.items()}
    assert M.comparability(cell, absent)["valid"] is False

    other_attackers = {n: dict(v) for n, v in base.items()}
    other_attackers["fedavg"] = {**base["fedavg"], "attacker_ids": ["c09"]}
    r = M.comparability(cell, other_attackers)
    assert r["valid"] is False and any("different attackers" in p for p in r["problems"])


def test_the_proposed_internals_are_persisted_for_every_round(audit_runs):
    for run in audit_runs:
        prop = run["methods"]["proposed"]
        rounds = prop["client_rounds"]
        assert len(rounds) == run["protocol"]["rounds"] == 30
        assert [r["round"] for r in rounds] == list(range(1, 31))
        for r in rounds:
            assert len(r["clients"]) == run["client_count"]
            for c in r["clients"]:
                assert set(c) == {"client_id", "T", "p_malicious", "S_k", "alpha_k"}
                assert c["S_k"] == pytest.approx(c["T"] * (1.0 - c["p_malicious"]), abs=1e-9)
            assert sum(c["alpha_k"] for c in r["clients"]) == pytest.approx(1.0, abs=1e-9)
        graphs = prop["graph_rounds"]
        assert len(graphs) == 30 and [g["round"] for g in graphs] == list(range(1, 31))
        for g in graphs:
            assert g["min_similarity"] == 0.30 and g["top_k"] == min(4, run["client_count"] - 1)
            for e in g["edges"]:
                assert e["weight"] >= 0.30


def test_the_absence_of_a_ledger_is_recorded_rather_than_silent(audit_runs):
    for run in audit_runs:
        for name, res in run["methods"].items():
            assert res["ledger"] is None
            assert "no ledger is built" in res["ledger_note"]


def test_the_aggregate_artifact_references_the_per_run_detail():
    doc = json.loads((ROOT / M.OUT_DIR / "matrix_results.json").read_text())
    assert "detail_note" in doc
    for run in doc["runs"]:
        assert run["detail"] == f"runs/{run['experiment_id']}.json"
        assert (ROOT / M.OUT_DIR / run["detail"]).exists()
        # the heavy per-round detail is in that file, not duplicated into the aggregate
        for name, res in run["methods"].items():
            assert "rounds" not in res and "client_rounds" not in res
            assert res["rounds_recorded"] >= 30
        # but the configuration, the metrics and the checks are all still here
        assert run["test_set_sha256"] and run["attacker_ids"] is not None
        assert run["comparability"]["valid"] is True


def test_load_runs_returns_the_full_detail():
    runs = M.load_runs(ROOT)
    assert runs, "no completed runs on disk"
    for run in runs:
        assert "client_rounds" in run["methods"]["proposed"]
        assert len(run["methods"]["fedavg"]["rounds"]) == 30


def test_the_aggregate_means_are_recomputable_from_the_seed_level_rows():
    doc = json.loads((ROOT / M.OUT_DIR / "aggregate_results.json").read_text())
    for block in ("all_configurations", "primary_configurations", "degenerate_stress_results"):
        for row in doc[block]["record_level"]:
            raw = row["raw_seed_results"]
            assert raw and len(raw) == row["f1"]["n"]
            for metric in ("accuracy", "precision", "recall", "f1"):
                assert row[metric]["mean"] == pytest.approx(
                    float(np.mean([r[metric] for r in raw])), abs=1e-12), (block, metric)
            for key in ("method", "scenario", "attacker_fraction", "client_count", "partition"):
                assert key in row


def test_the_audit_set_covers_the_five_dimensions(audit_runs):
    by = {r["experiment_id"]: r for r in audit_runs}
    if len(by) < 4:
        pytest.skip("the full audit set has not been run")
    assert by["B_independent_f20_K10_iid_s100"]["fraction_applies"] is True        # fraction sweep
    assert by["A_single_pinned_K10_iid_s100"]["fraction_applies"] is False         # pinned scenario
    assert by["F_majority_f60_K15_iid_s100"]["client_count"] == 15                 # K = 15
    assert by["E_stealthy_f30_K10_non_iid_s100"]["partition"] == "non_iid"         # non-IID
    assert by["F_majority_f60_K15_iid_s100"]["degenerate_configuration"] is True   # degeneracy
    assert all(r["complete"] is True for r in audit_runs)
