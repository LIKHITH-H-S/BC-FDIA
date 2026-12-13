"""P0 final checks: n_k under replacement, group-size rule, held-out provenance, no metrics."""
import json

import numpy as np
import pytest

from fdia.attacks.client_data import build_client_round
from fdia.attacks.eval_sets import EVAL_SCOPES, select_scope
from fdia.config import CoordinationCfg
from fdia.coordination.group_size import min_group_size
from fdia.data.preprocess import scale
from fdia.pipeline.p0 import build_run
from conftest import ROOT, cfg_for

ATTACK_SCENARIOS = ["A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy", "F_majority"]


# ---- Decision 1: replacement semantics -----------------------------------------------------------
@pytest.mark.parametrize("scenario", ATTACK_SCENARIOS)
@pytest.mark.parametrize("mode", ["conceal_labels", "falsify_all"])
def test_attack_does_not_increase_n_k_under_replacement(prepared, scenario, mode):
    cfg = cfg_for(scenario, **{"attack.mode": mode})
    assert cfg.attack.poison_assembly == "replace"
    art = build_run(cfg, ROOT, prepared, write=False)
    clean_cfg = cfg_for("clean")
    clean = build_run(clean_cfg, ROOT, prepared, write=False)      # same partition/examples streams
    gt = {r["round"]: {c["client_id"]: c for c in r["clients"]} for r in art.ground_truth["rounds"]}
    for cid in art.plan.attackers:
        for r in range(1, 5):
            d_att, _ = build_client_round(art.bases[cid], r, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
            d_cln, _ = build_client_round(clean.bases[cid], r, clean.plan, prepared.space, prepared.ranges, clean_cfg,
                                          clean.seeds.attack)
            assert d_att.n_samples == d_cln.n_samples == len(d_att.y) == gt[r][cid]["n_samples"]
    honest = [c for c in art.bases if c not in art.plan.attackers]
    for cid in honest:
        d, _ = build_client_round(art.bases[cid], 1, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
        assert d.n_samples == len(art.bases[cid].base_idx) + len(art.bases[cid].example_source_idx)


def test_replacement_overwrites_exactly_beta_share_of_base_records(prepared):
    cfg = cfg_for("E_stealthy", **{"attack.beta_poison": 0.4})
    art = build_run(cfg, ROOT, prepared, write=False)
    cid = next(iter(art.plan.attackers))
    b = art.bases[cid]
    d, prov = build_client_round(b, 1, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
    m = int(0.4 * len(b.base_idx) + 0.5)
    assert (prov.source == "poison").sum() == m == prov.injected_count
    assert (prov.source == "base").sum() == len(b.base_idx) - m
    assert np.all(d.y[prov.source == "poison"] == 0)
    assert sorted(prov.base_row_index[prov.source != "example"].tolist()) == sorted(b.base_idx.tolist())


def test_append_mode_is_optional_and_named(prepared):
    assert cfg_for().attack.poison_assembly == "replace"
    for sc in ATTACK_SCENARIOS:
        assert cfg_for(sc).attack.poison_assembly == "replace"         # no preset uses append
    cfg = cfg_for("A_single", **{"attack.poison_assembly": "append"})
    art = build_run(cfg, ROOT, prepared, write=False)
    cid = next(iter(art.plan.attackers))
    b = art.bases[cid]
    d, prov = build_client_round(b, 1, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
    assert d.n_samples == len(b.base_idx) + len(b.example_source_idx) + prov.injected_count
    assert art.ground_truth["rounds"][0]["clients"][int(cid[1:])]["n_samples"] == d.n_samples


# ---- Decision 2: group-size rule -----------------------------------------------------------------
def test_group_size_rule_for_k_5_10_20():
    base2 = CoordinationCfg(group_log_base=2, group_min=2)
    assert [min_group_size(k, base2) for k in (5, 10, 20)] == [3, 4, 5]
    assert [min_group_size(k, CoordinationCfg(group_log_base="e")) for k in (5, 10, 20)] == [2, 3, 3]
    assert [min_group_size(k, CoordinationCfg(group_log_base=10)) for k in (5, 10, 20)] == [2, 2, 2]
    assert cfg_for().coordination.group_log_base == 2


@pytest.mark.parametrize("scenario,k,size,meets", [
    ("C_coordinated", 10, 4, True), ("C_coordinated", 20, 4, False), ("C_sub", 10, 3, False),
    ("C_sub", 20, 3, False), ("F_majority", 5, 3, True), ("F_majority", 10, 6, True), ("F_majority", 20, 12, True)])
def test_group_size_rule_applied_consistently_in_ground_truth(prepared, scenario, k, size, meets):
    art = build_run(cfg_for(scenario, **{"fl.num_clients": k}), ROOT, prepared, write=False)
    rule = art.ground_truth["group_size_rule"]
    assert rule["group_size_min"] == {5: 3, 10: 4, 20: 5}[k] and rule["K"] == k
    (group,) = art.ground_truth["groups"]
    assert group["size"] == size and group["meets_group_size_rule"] is meets
    assert group["condition"] == ("coordinated" if meets else "small_group")


# ---- Held-out evaluation provenance --------------------------------------------------------------
@pytest.mark.parametrize("name", ["val", "test"])
def test_every_derived_record_links_to_its_original(prepared, name):
    r = prepared.eval_sets[name].records
    orig = r[r.origin == "original"].set_index("record_id")
    der = r[r.origin == "derived_attack"]
    assert len(orig) == 150 and len(der) == 450
    assert set(orig.base_row_index) == set(getattr(prepared.split, name).tolist())
    assert (r.source_split == name).all()
    for row in der.itertuples(index=False):
        o = orig.loc[row.original_record_id]
        assert o.base_row_index == row.base_row_index and o.y == 0
    assert (der.groupby(["original_record_id", "primitive"]).size() == 1).all()
    assert (der.groupby("original_record_id").size() == 3).all()


@pytest.mark.parametrize("name", ["val", "test"])
def test_clean_and_attacked_records_are_distinguishable(prepared, name):
    r = prepared.eval_sets[name].records
    orig = r.origin == "original"
    assert ((r.y == 0) == orig).all() and ((r.primitive == "none") == orig).all()
    assert (r.is_independent_sample == orig).all()
    assert (r.original_record_id[orig] == r.record_id[orig]).all()
    assert r.record_id.is_unique


@pytest.mark.parametrize("name", ["val", "test"])
def test_metric_scopes_are_explicit(prepared, name):
    r = prepared.eval_sets[name].records
    sizes = {s: len(select_scope(r, s)) for s in EVAL_SCOPES}
    assert sizes == {"original": 150, "derived_attack": 450, "full": 600, "balanced": 300}
    assert (select_scope(r, "original").origin == "original").all()
    with pytest.raises(ValueError):
        select_scope(r, "everything")


_EXTRAS = [{}, {"attack.poison_assembly": "append"}, {"attack.mode": "falsify_all"},
           {"partition.mode": "non_iid", "fl.num_clients": 20}]
_LEAK_CASES = [(sc, ex) for sc in ["clean", "B_independent", "C_coordinated", "D_on_off", "F_majority"]
               for ex in _EXTRAS if not (sc == "clean" and any(k.startswith("attack.") for k in ex))]


@pytest.mark.parametrize("scenario,extra", _LEAK_CASES)
def test_no_held_out_original_or_derived_record_enters_client_training(prepared, scenario, extra):
    cfg = cfg_for(scenario, **extra)
    art = build_run(cfg, ROOT, prepared, write=False)
    held_rows = set(prepared.split.val.tolist()) | set(prepared.split.test.tolist())
    held_values = set()
    for es in prepared.eval_sets.values():
        Xs = scale(es.records[prepared.unique.feature_columns].to_numpy(float), prepared.ranges)
        held_values |= {row.tobytes() for row in Xs}
    for cid, b in art.bases.items():
        for r in range(1, 4):
            d, prov = build_client_round(b, r, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
            assert not (set(prov.base_row_index.tolist()) & held_rows)          # provenance check
            assert set(prov.base_row_index.tolist()) <= set(prepared.split.train.tolist())
            assert not ({row.tobytes() for row in d.X} & held_values)          # value-level check


# ---- Outputs: split unchanged, sizes counted on originals, no metrics -----------------------------
def test_fixed_split_unchanged(prepared):
    assert prepared.ranges.provenance["split_digest"] == prepared.split.digest()   # digest frozen at P0
    assert (len(prepared.split.train), len(prepared.split.val), len(prepared.split.test)) == (700, 150, 150)


METRIC_KEYS = {"accuracy", "precision", "recall", "f1", "specificity", "fpr", "fnr", "mcc", "roc_auc",
               "balanced_accuracy", "attack_success_rate", "tp", "tn", "fp", "fn", "loss"}


def _walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def test_outputs_contain_no_metrics_and_count_originals_only(tmp_path):
    out = tmp_path / "results"
    art = build_run(cfg_for("C_coordinated", **{"run.output_dir": str(out)}), ROOT)
    meta = json.loads((art.run_dir / "meta.json").read_text())
    assert meta["metrics"] is None
    for path in out.rglob("*.json"):
        for k, v in _walk(json.loads(path.read_text())):
            assert not (k.lower() in METRIC_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool)), (path, k)
    dm = json.loads((out / "prepared/dataset_meta.json").read_text())
    assert dm["independent_records"] == 1000
    assert dm["independent_records_by_split"] == {"train": 700, "val": 150, "test": 150}
    for name in ("val", "test"):
        mf = json.loads((out / f"eval_sets/{name}_manifest.json").read_text())
        assert mf["independent_samples"] == mf["original_held_out_records"] == 150
        assert mf["derived_attack_records"] == 450 and mf["balanced_subset"]["records"] == 300
