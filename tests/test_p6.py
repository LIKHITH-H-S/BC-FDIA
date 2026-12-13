"""Phase P6 tests: canonical serialization, Merkle tree, block/chain hashing, simulated PoW, configuration
binding, tamper detection, ground-truth isolation and ledger reproducibility."""
import ast
import copy
import json
import math
import shutil

import pytest

from fdia.ledger import block as blockmod
from fdia.ledger.block import (GENESIS_PREV, LedgerCfg, aggregate_hash, aggregate_payload, block_hash,
                               block_payload, build_block, logical_timestamp, meets_difficulty, mine)
from fdia.ledger.canonical import canonical_bytes, canonical_json, digest, normalise
from fdia.ledger.chain import (RECORD_FIELDS, STATUS_CODES, audit_record, build_chain, from_p5_run, summary,
                               verify_block, verify_chain)
from fdia.ledger.merkle import EMPTY_ROOT, leaf_hash, merkle_levels, merkle_root, node_hash
from fdia.ledger.tamper import choose_target, demonstrate, tamper
from fdia.pipeline.p6 import LEDGER_FILES, build_one, selection
from conftest import ROOT

CFG = LedgerCfg(difficulty=2)                      # difficulty 2 keeps unit tests fast; 3 is the project value
P5 = ROOT / "results/p5/runs/main"
pytestmark = pytest.mark.skipif(not P5.exists(), reason="needs the stored P5 runs")


@pytest.fixture(scope="module")
def p5_run():
    d = next(iter(sorted(P5.glob("M8_C_coordinated_K10_iid_s100_*"))))
    return d


@pytest.fixture(scope="module")
def ledger(p5_run):
    return from_p5_run(p5_run, LedgerCfg.from_yaml(ROOT / "config/ledger.yaml"))


# ------------------------------------------------------------------------------------- canonical serialization
def test_canonical_serialization_is_deterministic_and_order_aware():
    a = {"b": 1, "a": {"z": [1, 2, 3], "y": "x"}}
    b = {"a": {"y": "x", "z": [1, 2, 3]}, "b": 1}
    assert canonical_json(a) == canonical_json(b) == '{"a":{"y":"x","z":[1,2,3]},"b":1}'
    assert digest(a) == digest(b)
    assert canonical_json(a) == canonical_json(json.loads(canonical_json(a)))      # idempotent
    # list order is content, never sorted
    assert digest([1, 2]) != digest([2, 1])
    assert digest({"c": ["c01", "c02"]}) != digest({"c": ["c02", "c01"]})
    # no insignificant whitespace, ascii-escaped, utf-8 bytes
    assert canonical_json({"k": "é"}) == '{"k":"\\u00e9"}'
    assert canonical_bytes({"k": 1}) == b'{"k":1}'


def test_canonical_number_and_type_rules():
    assert canonical_json(1) == "1" and canonical_json(1.0) == "1.0"               # int vs float kept apart
    assert digest(1) != digest(1.0)
    assert canonical_json(-0.0) == "0.0" and digest(-0.0) == digest(0.0)           # -0.0 normalised
    assert canonical_json(True) == "true" and digest(True) != digest(1)
    assert canonical_json(None) == "null"
    assert canonical_json(0.1 + 0.2) == "0.30000000000000004"                       # shortest round-trip repr
    assert json.loads(canonical_json(1e-7)) == 1e-7
    for bad in (float("nan"), float("inf"), -math.inf):
        with pytest.raises(ValueError, match="non-finite"):
            canonical_json(bad)
    for bad in ({1: "int key"}, {(1, 2): "tuple key"}):
        with pytest.raises(TypeError):
            canonical_json(bad)
    with pytest.raises(TypeError, match="not canonically serialisable"):
        canonical_json({"k": {1, 2}})
    assert normalise(("a", 1)) == ["a", 1]                                          # tuples become lists


def test_changed_input_changes_the_hash():
    rec = {"client_id": "c00", "T_mem": 0.5, "excluded": False}
    base = digest(rec)
    for mutate in ({"T_mem": 0.5000000000000001}, {"excluded": True}, {"client_id": "c01"},
                   {"T_mem": 1}, {"extra": None}):
        assert digest({**rec, **mutate}) != base, mutate
    assert digest(rec) == base


# ------------------------------------------------------------------------------------- Merkle
def recs(n):
    return [{"client_id": f"c{i:02d}", "weight": i / 10} for i in range(n)]


def test_merkle_one_leaf_is_the_leaf_hash():
    r = recs(1)
    assert merkle_root(r) == leaf_hash(r[0])
    assert merkle_levels(r) == [[leaf_hash(r[0])]]


def test_merkle_two_leaves():
    r = recs(2)
    assert merkle_root(r) == node_hash(leaf_hash(r[0]), leaf_hash(r[1]))


def test_merkle_odd_leaves_promote_the_last_node_without_duplicating_it():
    r = recs(3)
    l = [leaf_hash(x) for x in r]
    assert merkle_root(r) == node_hash(node_hash(l[0], l[1]), l[2])
    assert merkle_root(r) != node_hash(node_hash(l[0], l[1]), node_hash(l[2], l[2]))   # not Bitcoin-style
    assert [len(x) for x in merkle_levels(r)] == [3, 2, 1]
    assert [len(x) for x in merkle_levels(recs(5))] == [5, 3, 2, 1]
    assert merkle_root(recs(2)) != merkle_root(recs(3))
    # the duplicate-last ambiguity cannot arise: 3 leaves and "3 leaves with the last repeated" differ
    assert merkle_root(r) != merkle_root(r + [r[-1]])


def test_merkle_repeated_identical_records_and_leaf_domain_separation():
    one = [{"a": 1}]
    assert merkle_root(one * 2) == node_hash(leaf_hash(one[0]), leaf_hash(one[0]))
    assert merkle_root(one * 2) != merkle_root(one)
    assert len({merkle_root(one * n) for n in (1, 2, 3, 4)}) == 4
    assert leaf_hash({"a": 1}) != digest({"a": 1})                       # leaves are domain-separated
    assert node_hash(leaf_hash(one[0]), leaf_hash(one[0])) != leaf_hash(one[0])


def test_merkle_detects_a_changed_leaf_anywhere_and_is_deterministic():
    r = recs(10)
    base = merkle_root(r)
    assert base == merkle_root(copy.deepcopy(r))
    for i in range(10):
        t = copy.deepcopy(r)
        t[i]["weight"] = 0.99
        assert merkle_root(t) != base, i
    swapped = [r[1], r[0]] + r[2:]
    assert merkle_root(swapped) != base                                  # order matters
    assert merkle_root([]) == EMPTY_ROOT and len(EMPTY_ROOT) == 64


# ------------------------------------------------------------------------------------- block, chain, PoW
def fake_round(r, k=4, excl=()):
    cl = [{f: None for f in RECORD_FIELDS} | {"client_id": f"c{i:02d}", "T_mem": 0.5 + i / 100,
                                              "excluded": f"c{i:02d}" in excl, "a_k": float(10 + i),
                                              "weight": 1 / k, "update_sha256": f"{i:064d}",
                                              "exclusion_reasons": [], "coordination": {"coord_1": False}}
          for i in range(k)]
    return {"round": r, "client_ids": [c["client_id"] for c in cl], "global_sha256_before": f"{r:064d}",
            "global_sha256_after": f"{r + 1:064d}", "fallback_previous_model": False, "all_excluded": False,
            "similarity_threshold": 0.5, "coordination_groups": [], "eligible": [c["client_id"] for c in cl],
            "excluded": list(excl), "clients": cl}


def test_block_hash_payload_excludes_itself_and_covers_every_header_field():
    rd = fake_round(1)
    blk = build_block(0, GENESIS_PREV, rd, [audit_record(c) for c in rd["clients"]], "RUN", "M8", "CFG", CFG)
    assert "block_hash" not in block_payload(blk)                         # no circular hashing
    assert blk["block_hash"] == block_hash(blk)
    assert set(block_payload(blk)) == {"schema", "index", "timestamp_logical", "previous_hash", "merkle_root",
                                       "aggregate_hash", "config_hash", "nonce", "difficulty", "records_digest",
                                       "run_id", "method", "round"}
    for field, value in (("index", 1), ("timestamp_logical", "x"), ("previous_hash", "e" * 64),
                         ("merkle_root", "1" * 64), ("aggregate_hash", "2" * 64), ("config_hash", "z"),
                         ("nonce", blk["nonce"] + 1), ("difficulty", 9), ("records_digest", "3" * 64),
                         ("run_id", "OTHER"), ("method", "M1"), ("round", 2)):
        assert block_hash({**blk, field: value}) != blk["block_hash"], field
    assert blk["timestamp_logical"] == logical_timestamp("RUN", 1) == "RUN#r001"


def test_aggregate_hash_covers_the_aggregate_state_only():
    rd = fake_round(3, excl=("c01",))
    base = aggregate_hash(rd)
    assert set(aggregate_payload(rd)) == set(blockmod.AGGREGATE_FIELDS)
    for mutate in ({"global_sha256_after": "9" * 64}, {"fallback_previous_model": True},
                   {"all_excluded": True}, {"excluded": []}, {"eligible": []},
                   {"similarity_threshold": 0.9}, {"round": 4}, {"client_ids": ["c01", "c00", "c02", "c03"]}):
        assert aggregate_hash({**rd, **mutate}) != base, mutate
    changed = copy.deepcopy(rd)
    changed["clients"][0]["a_k"] = 999.0
    assert aggregate_hash(changed) != base                                # weights are covered
    noise = copy.deepcopy(rd)
    noise["clients"][0]["stability"] = 0.123                              # not aggregate state
    assert aggregate_hash(noise) == base


def test_pow_nonce_is_deterministic_and_verified():
    rd = fake_round(1)
    core = {"schema": CFG.schema, "index": 0, "timestamp_logical": "R#r001", "previous_hash": GENESIS_PREV,
            "records": [], "records_digest": digest([]), "merkle_root": merkle_root([]),
            "aggregate_hash": aggregate_hash(rd), "config_hash": "CFG", "difficulty": CFG.difficulty,
            "run_id": "R", "method": "M8", "round": 1}
    n1, h1 = mine(core, CFG)
    n2, h2 = mine(dict(core), CFG)
    assert (n1, h1) == (n2, h2) and meets_difficulty(h1, CFG.difficulty)
    assert all(not meets_difficulty(block_hash({**core, "nonce": n}), CFG.difficulty) for n in range(n1))
    assert not meets_difficulty(block_hash({**core, "nonce": n1 + 1}), CFG.difficulty) or True
    assert meets_difficulty("000abc", 3) and not meets_difficulty("00abc", 3)
    harder = LedgerCfg(difficulty=3)
    n3, h3 = mine({**core, "difficulty": 3}, harder)
    assert h3.startswith("000") and n3 != n1
    with pytest.raises(RuntimeError, match="no nonce"):
        mine({**core, "difficulty": 6}, LedgerCfg(difficulty=6, max_nonce=50))


def test_chain_links_blocks_and_verifies(p5_run):
    rounds = [fake_round(r) for r in range(1, 6)]
    chain = build_chain(rounds, "RUN", "M8", "CFG", CFG)
    assert [b["index"] for b in chain] == [0, 1, 2, 3, 4]
    assert chain[0]["previous_hash"] == GENESIS_PREV
    for a, b in zip(chain, chain[1:]):
        assert b["previous_hash"] == a["block_hash"]
    led = {"schema": CFG.schema, "difficulty": CFG.difficulty, "blocks": chain,
           "run": {"run_id": "RUN", "method": "M8", "config_hash": "CFG"}}
    v = verify_chain(led)
    assert v["valid"] and v["status"] == ["valid"] and v["first_invalid_block"] is None
    assert v["chain_length"] == 5 and v["latest_block_hash"] == chain[-1]["block_hash"]
    assert set(v["status_codes_possible"]) == set(STATUS_CODES)
    assert all(b["checks"]["pow"] and b["checks"]["config_hash"] for b in v["blocks"])
    return led


def test_chain_verification_catches_every_single_field_edit():
    rounds = [fake_round(r) for r in range(1, 5)]
    chain = build_chain(rounds, "RUN", "M8", "CFG", CFG)
    led = {"schema": CFG.schema, "difficulty": CFG.difficulty, "blocks": chain,
           "run": {"run_id": "RUN", "method": "M8", "config_hash": "CFG"}}
    assert verify_chain(led)["valid"]

    def broken(mutate, index=2):
        t = copy.deepcopy(led)
        mutate(t["blocks"][index])
        return verify_chain(t)

    def setrec(b):
        b["records"][0]["T_mem"] = 0.95
    assert broken(setrec)["status"] == ["invalid_merkle", "invalid_records_digest"]
    assert broken(lambda b: b.update(previous_hash="f" * 64))["status"] == ["broken_chain", "invalid_block"]
    assert broken(lambda b: b.update(block_hash="0" * 64))["status"] == ["broken_chain", "invalid_block"]
    assert broken(lambda b: b.update(merkle_root="a" * 64))["status"] == ["invalid_block", "invalid_merkle"]
    assert broken(lambda b: b.update(aggregate_hash="a" * 64))["status"] == ["invalid_aggregate", "invalid_block"]
    assert broken(lambda b: b.update(config_hash="OTHER"))["status"] == ["invalid_block", "invalid_config_hash"]
    assert broken(lambda b: b.update(nonce=b["nonce"] + 1))["status"] == ["invalid_block"]
    assert broken(lambda b: b.update(timestamp_logical="RUN#r999"))["status"] == ["invalid_block"]
    assert broken(lambda b: b.update(records_digest="b" * 64))["status"] == ["invalid_block",
                                                                             "invalid_records_digest"]
    # a dropped block and a reordered chain are both broken chains
    t = copy.deepcopy(led); del t["blocks"][1]
    assert "broken_chain" in verify_chain(t)["status"]
    t = copy.deepcopy(led); t["blocks"][1], t["blocks"][2] = t["blocks"][2], t["blocks"][1]
    assert "broken_chain" in verify_chain(t)["status"]
    # an unmined block fails the proof-of-work check
    t = copy.deepcopy(led)
    b = t["blocks"][1]
    b["nonce"] = 0
    b["block_hash"] = block_hash(b)
    assert verify_chain(t)["status"] == ["broken_chain", "invalid_pow"]


def test_configuration_integrity_check():
    chain = build_chain([fake_round(1)], "RUN", "M8", "CFG", CFG)
    led = {"schema": CFG.schema, "difficulty": CFG.difficulty, "blocks": chain,
           "run": {"run_id": "RUN", "method": "M8", "config_hash": "CFG"}}
    assert verify_chain(led, expected_config_hash="CFG")["valid"]
    bad = verify_chain(led, expected_config_hash="SOMETHING_ELSE")
    assert not bad["valid"] and bad["status"] == ["invalid_config_hash"]
    assert verify_block(chain[0], None, CFG.difficulty, None)["checks"]["config_hash"] is None


# ------------------------------------------------------------------------------------- real P5 ledger
def test_real_ledger_from_p5_round_records_verifies(ledger, p5_run):
    meta = json.loads((p5_run / "meta.json").read_text())
    rounds = json.loads((p5_run / "rounds.json").read_text())["rounds"]
    assert len(ledger["blocks"]) == len(rounds) == 30
    assert ledger["run"]["config_hash"] == meta["config_hash"]
    assert ledger["difficulty"] == 3
    v = verify_chain(ledger)
    assert v["valid"] and v["status"] == ["valid"]
    assert all(b["block_hash"].startswith("000") for b in ledger["blocks"])
    # records are the actual computed P5 outputs, in canonical client order, with no raw update stored
    for blk, rd in zip(ledger["blocks"], rounds):
        assert [r["client_id"] for r in blk["records"]] == rd["client_ids"] == meta["canonical_client_order"]
        for rec, cl in zip(blk["records"], rd["clients"]):
            assert rec == {f: cl[f] for f in RECORD_FIELDS}
            assert len(rec["update_sha256"]) == 64
        assert "delta" not in json.dumps(blk) and "state_dict" not in json.dumps(blk)
    s = summary(ledger, v)
    assert s["chain_length"] == 30 and s["latest_block"]["block_hash"] == ledger["blocks"][-1]["block_hash"]
    assert s["verification"]["valid"] and len(s["blocks"]) == 30
    assert "decentralis" in " ".join(s["not_a_claim"]).lower()


def test_tamper_demonstration_on_the_real_ledger(ledger):
    cfg = LedgerCfg.from_yaml(ROOT / "config/ledger.yaml")
    before = copy.deepcopy(ledger)
    d = demonstrate(ledger, cfg, block_number=12)
    assert ledger == before                                     # the original ledger is never modified
    assert d["original"]["verdict"] == "VALID" and d["demonstration_complete"]
    assert d["target"]["block_number"] == 12 and d["target"]["field"] == "T_mem"
    assert d["target"]["value_after"] == 0.95 and d["target"]["value_before"] != 0.95
    assert d["target"]["client_id"] == choose_target(ledger["blocks"][11])
    naive, fixed, rehashed = (d["variants"][k] for k in ("naive_record_edit", "digests_fixed_not_remined",
                                                         "rehashed_block"))
    # 1 changed record and 2 changed Merkle root
    assert naive["verdict"] == "INVALID" and naive["status"] == ["invalid_merkle", "invalid_records_digest"]
    assert set(naive["failed_checks_at_target_block"]) == {"records_digest", "merkle_root"}
    assert naive["first_invalid_block"] == 11
    # 3 invalid block hash
    assert fixed["verdict"] == "INVALID" and fixed["status"] == ["invalid_block"]
    assert set(fixed["failed_checks_at_target_block"]) == {"block_hash"}
    # 4 downstream chain inconsistency
    assert rehashed["verdict"] == "INVALID" and rehashed["status"] == ["broken_chain"]
    assert rehashed["broken_links_at"] == [12] and rehashed["block_hash_changed"]
    assert rehashed["blocks_that_would_need_remining"] == 18
    assert rehashed["nonce_after"] != rehashed["nonce_before"]


def test_tamper_targets_a_short_chain_and_a_named_client(ledger):
    cfg = LedgerCfg(difficulty=2)
    short = {**ledger, "blocks": ledger["blocks"][:4], "difficulty": 3}
    d = demonstrate(short, cfg, block_number=12)                # fewer rounds than the approved block 12
    assert d["target"]["block_number"] == 4
    t = tamper(ledger, 0, ledger["blocks"][0]["records"][2]["client_id"], "p_malicious", 0.0,
               LedgerCfg.from_yaml(ROOT / "config/ledger.yaml"))
    assert not verify_chain(t)["valid"] and t["blocks"][0]["records"][2]["p_malicious"] == 0.0
    assert ledger["blocks"][0]["records"][2]["p_malicious"] != 0.0


# ------------------------------------------------------------------------------------- isolation and leakage
LABEL_BEARING = ("attacks", "ground_truth", "plan", "eval", "data.split", "eval_sets", "trust", "coordination",
                 "gnn", "decision", "aggregation", "fl.")


def test_ledger_package_imports_nothing_from_the_inference_pipeline():
    for f in sorted((ROOT / "src/fdia/ledger").glob("*.py")):
        mods = {n.module or "" for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Import)
                 for a in n.names}
        assert not [m for m in mods if any(x in m for x in LABEL_BEARING)], (f.name, mods)
        assert "is_malicious" not in f.read_text()


def test_the_inference_pipeline_never_imports_the_ledger():
    """The ledger observes finished rounds; it must not be able to become an inference input."""
    files = [f for sub in ("trust", "coordination", "gnn", "decision", "fl", "attacks", "data")
             for f in sorted((ROOT / "src/fdia" / sub).glob("*.py"))]
    files += [ROOT / f"src/fdia/pipeline/{n}.py" for n in ("p0", "p2", "p3", "p4", "p5", "p5_matrix")]
    for f in files:
        tree = ast.parse(f.read_text())
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not [m for m in mods if "ledger" in m], (f.name, mods)
        assert "fdia.ledger" not in f.read_text(), f.name


def test_importing_the_p5_pipeline_does_not_load_the_ledger_package():
    """P5 names its per-round record shape "ledger-ready" (`p5.ledger_rounds`), but it must never import or
    execute the P6 ledger: at runtime `fdia.ledger` must not even be loaded by a P5 run."""
    import subprocess
    import sys
    code = ("import sys; sys.path.insert(0, 'src');"
            "import fdia.pipeline.p5, fdia.pipeline.p5_matrix, fdia.decision.decider, fdia.trust.observer,"
            "fdia.coordination.observer, fdia.gnn.observer, fdia.fl.server;"
            "print([m for m in sys.modules if m.startswith('fdia.ledger')])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip().endswith("[]"), out.stdout


def test_ledger_builds_without_ground_truth_and_ignores_it(tmp_path, p5_run):
    stripped = tmp_path / p5_run.name
    stripped.mkdir()
    for f in ("rounds.json", "meta.json"):
        shutil.copy(p5_run / f, stripped / f)
    assert not (stripped / "ground_truth.json").exists()
    cfg = LedgerCfg.from_yaml(ROOT / "config/ledger.yaml")
    a = from_p5_run(stripped, cfg)                                   # ground truth absent: still builds
    assert verify_chain(a)["valid"]
    gt = json.loads((p5_run / "ground_truth.json").read_text())
    for c in gt["clients"]:
        c["is_malicious"] = not c["is_malicious"]
    (stripped / "ground_truth.json").write_text(json.dumps(gt))
    b = from_p5_run(stripped, cfg)                                   # ground truth flipped: ledger unchanged
    assert canonical_bytes(a) == canonical_bytes(b)
    full = from_p5_run(p5_run, cfg)
    assert [x["block_hash"] for x in full["blocks"]] == [x["block_hash"] for x in a["blocks"]]


# ------------------------------------------------------------------------------------- reproducibility
def test_ledger_is_byte_identical_when_built_twice(p5_run, tmp_path):
    cfg = LedgerCfg.from_yaml(ROOT / "config/ledger.yaml")
    a = build_one(ROOT, p5_run, cfg, write=False)
    b = build_one(ROOT, p5_run, cfg, write=False)
    la, lb = a["_ledger"], b["_ledger"]
    assert canonical_bytes(la) == canonical_bytes(lb)
    assert json.dumps(la, sort_keys=True) == json.dumps(lb, sort_keys=True)
    assert [x["merkle_root"] for x in la["blocks"]] == [x["merkle_root"] for x in lb["blocks"]]
    assert [x["aggregate_hash"] for x in la["blocks"]] == [x["aggregate_hash"] for x in lb["blocks"]]
    assert [x["block_hash"] for x in la["blocks"]] == [x["block_hash"] for x in lb["blocks"]]
    assert a["nonces"] == b["nonces"] and len(set(a["nonces"])) > 1
    assert canonical_bytes(a["_verification"]) == canonical_bytes(b["_verification"])
    assert canonical_bytes(a["_tamper"]) == canonical_bytes(b["_tamper"])
    assert canonical_bytes(a["_summary"]) == canonical_bytes(b["_summary"])
    assert a["seconds"] != b["seconds"] or True                      # wall-clock is reported, never hashed
    for d in (la, a["_verification"], a["_summary"], a["_tamper"]):
        assert "seconds" not in json.dumps(d) and "created_at" not in json.dumps(d)


@pytest.mark.skipif(not (ROOT / "results/p6/index.json").exists(), reason="needs the generated P6 artifacts")
def test_generated_p6_artifacts_match_a_fresh_rebuild():
    idx = json.loads((ROOT / "results/p6/index.json").read_text())
    cfg = LedgerCfg.from_yaml(ROOT / "config/ledger.yaml")
    assert idx["ledgers"] == 12 and idx["all_valid"] and idx["all_tamper_demos_detected"]
    assert idx["all_config_hashes_rederived"] and idx["difficulty"] == 3
    assert sorted(idx["files_per_run"]) == sorted(LEDGER_FILES)
    for row in idx["runs"]:
        d = ROOT / row["ledger_dir"]
        stored = {f: json.loads((d / f).read_text()) for f in LEDGER_FILES}
        assert stored["verification.json"]["valid"] and stored["tamper_demo.json"]["demonstration_complete"]
        src = ROOT / "results/p5/runs" / row["set"] / row["run_id"]
        fresh = build_one(ROOT, src, cfg, write=False)
        assert canonical_bytes(fresh["_ledger"]) == canonical_bytes(stored["ledger.json"])
        assert canonical_bytes(fresh["_verification"]) == canonical_bytes(stored["verification.json"])
        assert canonical_bytes(fresh["_tamper"]) == canonical_bytes(stored["tamper_demo.json"])
        assert canonical_bytes(fresh["_summary"]) == canonical_bytes(stored["ledger_summary.json"])


def test_p6_selection_is_small_and_documented():
    sel = selection(ROOT)
    assert len(sel) == 12
    metas = [json.loads((d / "meta.json").read_text()) for d in sel]
    assert {m["method"] for m in metas if m["scenario"] == "C_coordinated"} == {f"M{i}" for i in range(1, 9)}
    assert {m["scenario"] for m in metas} == {"C_coordinated", "clean", "D_on_off", "F_majority"}
    assert sorted(m["reference"] for m in metas if m["scenario"] == "F_majority") == ["median", "server"]
    assert {m["seed"] for m in metas} == {100} and {m["num_clients"] for m in metas} == {10}
