"""Tests 10-12: seed-stream independence and byte-level reproducibility."""
import json
import shutil

import numpy as np

from fdia.attacks.plan import build_plan
from fdia.data.partition import make_partition
from fdia.data.split import make_split
from fdia.pipeline.p0 import build_run
from fdia.seeding import rng, seed_plan
from conftest import ROOT, cfg_for


# 10 --------------------------------------------------------------------------------------------
def test_changing_attack_seed_or_attack_config_keeps_split_and_partition(prepared):
    base_cfg = cfg_for("C_coordinated")
    variants = [
        cfg_for("C_coordinated", **{"seeds.overrides.attack": 12345}),
        cfg_for("E_stealthy"),
        cfg_for("B_independent", **{"attack.attacker_fraction": 0.4}),
    ]
    ref_seeds = seed_plan(base_cfg)
    ref_split = make_split(1000, base_cfg.split, ref_seeds.split)
    ref_parts = make_partition(ref_split.train, prepared.unique.frame, 10, base_cfg.partition, ref_seeds.partition)
    for cfg in variants:
        s = seed_plan(cfg)
        split = make_split(1000, cfg.split, s.split)
        assert split.digest() == ref_split.digest()
        parts = make_partition(split.train, prepared.unique.frame, 10, cfg.partition, s.partition)
        assert all(np.array_equal(parts[c], ref_parts[c]) for c in ref_parts)
    assert seed_plan(variants[0]).attack != ref_seeds.attack           # the override really changed the attack stream


# 11 --------------------------------------------------------------------------------------------
def test_data_seed_and_attacker_selection_are_independent(prepared):
    a = cfg_for("E_stealthy")
    b = cfg_for("E_stealthy", **{"split.data_seed": 1})
    sa, sb = seed_plan(a), seed_plan(b)
    assert make_split(1000, a.split, sa.split).digest() != make_split(1000, b.split, sb.split).digest()
    # attacker identities come only from the attack stream: unchanged by data_seed ...
    assert set(build_plan(a, sa.attack, prepared.space).attackers) == set(build_plan(b, sb.attack, prepared.space).attackers)
    # ... and the attack stream never reuses the data stream, even for equal numeric seeds
    same = cfg_for("E_stealthy", **{"split.data_seed": 100, "seeds.run_seed": 100})
    ss = seed_plan(same)
    assert ss.attack != ss.split and ss.attack != ss.eval_sets
    assert not np.array_equal(rng(ss.attack, 1).permutation(10), rng(ss.split).permutation(10))
    # different test seeds draw different attacker sets (no accidental reuse across seeds)
    sets = {frozenset(build_plan(cfg_for("E_stealthy", **{"seeds.run_seed": s}),
                                 seed_plan(cfg_for("E_stealthy", **{"seeds.run_seed": s})).attack,
                                 prepared.space).attackers) for s in range(100, 105)}
    assert len(sets) > 1


# 12 --------------------------------------------------------------------------------------------
def _snapshot(run_dir):
    out = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            text = p.read_text()
            if p.name == "meta.json":
                d = json.loads(text)
                d.pop("created_at")
                text = json.dumps(d, sort_keys=True)
            out[p.relative_to(run_dir).as_posix()] = text
    return out


def test_rerun_same_config_and_seed_is_identical(tmp_path):
    snaps = []
    for _ in range(2):
        out = tmp_path / "results"
        cfg = cfg_for("D_on_off", **{"run.output_dir": str(out), "partition.mode": "non_iid"})
        art = build_run(cfg, ROOT)
        snaps.append((_snapshot(art.run_dir), _snapshot(out / "eval_sets"), _snapshot(out / "splits"),
                      _snapshot(out / "prepared"), art.run_id))
        shutil.rmtree(out)                                           # second run starts from nothing
    assert snaps[0] == snaps[1]
    assert len(snaps[0][0]) == 5     # meta, config, partition, attack_config, ground_truth


def test_output_location_does_not_change_run_identity(tmp_path):
    a = cfg_for("C_coordinated", **{"run.output_dir": str(tmp_path / "a")})
    b = cfg_for("C_coordinated", **{"run.output_dir": str(tmp_path / "b")})
    assert build_run(a, ROOT, write=False).run_id == build_run(b, ROOT, write=False).run_id
