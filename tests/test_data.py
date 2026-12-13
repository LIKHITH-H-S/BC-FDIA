"""Tests 1-3 and data-pipeline guards."""
import numpy as np
import pytest
from pydantic import ValidationError

from fdia.attacks.client_data import build_client_bases
from fdia.data.partition import make_partition
from fdia.data.preprocess import scale
from fdia.seeding import seed_plan
from conftest import ROOT, cfg_for


# 1 ---------------------------------------------------------------------------------------------
def test_deduplication_gives_exactly_1000_rows(prepared):
    s = prepared.unique.stats
    assert s["original_rows"] == 5000
    assert s["duplicate_rows_removed"] == 4000
    assert s["unique_rows"] == 1000 == len(prepared.unique.frame)
    assert not prepared.unique.frame.drop(columns=["base_row_index", "source_row"]).duplicated().any()
    assert len(prepared.unique.feature_columns) == 15
    assert "Unnamed: 15" not in prepared.unique.frame.columns
    for meta in ("Fault Type", "Failure Risk"):
        assert meta in prepared.unique.frame.columns and meta not in prepared.unique.feature_columns


# 2 ---------------------------------------------------------------------------------------------
def test_split_indices_disjoint_and_sized(prepared):
    sp = prepared.split
    tr, va, te = set(sp.train), set(sp.val), set(sp.test)
    assert (len(tr), len(va), len(te)) == (700, 150, 150)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(range(1000))


# 3 ---------------------------------------------------------------------------------------------
# C preset (4-member group) is defined for K >= 10; at K = 5 the coordinated case is scenario F.
_CASES = [(sc, mode, k) for sc in ["clean", "C_coordinated", "D_on_off", "F_majority"]
          for mode in ["iid", "non_iid"] for k in [5, 10, 20] if not (sc == "C_coordinated" and k == 5)]


@pytest.mark.parametrize("scenario,mode,k", _CASES)
def test_test_records_never_in_client_training(prepared, scenario, mode, k):
    cfg = cfg_for(scenario, **{"partition.mode": mode, "fl.num_clients": k})
    seeds = seed_plan(cfg)
    parts = make_partition(prepared.split.train, prepared.unique.frame, k, cfg.partition, seeds.partition)
    bases = build_client_bases(parts, prepared.features_raw, prepared.space, cfg, seeds.examples)
    held_out = set(prepared.split.test) | set(prepared.split.val)
    used = set()
    for b in bases.values():
        used |= set(b.base_idx.tolist()) | set(b.example_source_idx.tolist())
    assert not (used & held_out)
    assert used <= set(prepared.split.train)
    assert len(parts) == k


def test_unsupported_client_count_is_rejected():
    with pytest.raises(ValidationError, match="not supported"):
        cfg_for(**{"fl.num_clients": 7})


def test_seed_outside_role_range_is_rejected():
    with pytest.raises(ValidationError, match="outside"):
        cfg_for(**{"seeds.run_seed": 5, "run.role": "test"})


def test_calibration_runs_must_be_honest():
    with pytest.raises(ValidationError, match="honest-only"):
        cfg_for("E_stealthy", **{"run.role": "calibration", "seeds.run_seed": 200})


def test_clients_use_frozen_global_ranges(prepared):
    cfg = cfg_for()
    X = prepared.features_raw[prepared.split.train[:5]]
    assert np.allclose(scale(X, prepared.ranges), (X - prepared.ranges.lo) / (prepared.ranges.hi - prepared.ranges.lo))
    assert prepared.ranges.provenance["split_digest"] == prepared.split.digest()
    assert (ROOT / cfg.scaling.ranges_file).exists()
