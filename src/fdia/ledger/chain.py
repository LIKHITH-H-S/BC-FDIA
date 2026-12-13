"""Chain construction and verification for the simulated hash-linked blockchain ledger (P6).

The ledger is an AUDIT LAYER over completed P5 rounds. It reads the round records P5 already wrote
(`results/p5/runs/<set>/<run_id>/rounds.json`) plus that run's `meta.json`, and writes a hash-linked chain.
It never takes part in trust, coordination, GNN inference, the decision or aggregation, and it is never an input
to any of them: nothing in the P5 pipeline reads this package.

Audit record per client per round (exactly the fields P5 computed; no raw update is stored, only its SHA-256):
  client_id, n_k, n_effective                      - what the client reported and the capped value used
  trust_signal, trust, T, T_cur, T_mem, z,         - trust layer outputs (unused fields are null per method)
  trust_variance, stability, reliability
  coordination {coord_1..coord_4, gate,            - P3 detector indicators for that round
                coordinated, group_id}
  p_malicious, gnn_variant                         - GNN probability and variant (null for non-GNN methods)
  excluded, exclusion_reasons, status              - decision outputs
  a_k, weight                                      - unnormalised and normalised aggregation weights
  update_sha256                                    - digest of the client's model update (never the update)
Round-level fields hashed alongside them: round, client_ids, global model hashes before/after,
fallback_previous_model, all_excluded, similarity_threshold, coordination_groups, eligible, excluded.
"""
from __future__ import annotations

import json
from pathlib import Path

from .block import (AGGREGATE_FIELDS, BLOCK_FIELDS, LedgerCfg, aggregate_hash, block_hash, build_block,
                    GENESIS_PREV, logical_timestamp, meets_difficulty)
from .canonical import digest
from .merkle import merkle_root

RECORD_FIELDS = ("client_id", "n_k", "n_effective", "trust_signal", "trust", "T", "T_cur", "T_mem", "z",
                 "trust_variance", "stability", "reliability", "coordination", "p_malicious", "gnn_variant",
                 "excluded", "exclusion_reasons", "status", "a_k", "weight", "update_sha256")
ROUND_FIELDS = ("round", "client_ids", "global_sha256_before", "global_sha256_after", "fallback_previous_model",
                "all_excluded", "similarity_threshold", "coordination_groups", "eligible", "excluded")
STATUS_VALID = "valid"
STATUS_CODES = ("valid", "invalid_block", "invalid_merkle", "invalid_aggregate", "invalid_records_digest",
                "broken_chain", "invalid_config_hash", "invalid_pow")


def audit_record(client: dict) -> dict:
    missing = [f for f in RECORD_FIELDS if f not in client]
    if missing:
        raise KeyError(f"P5 client record is missing {missing}")
    return {f: client[f] for f in RECORD_FIELDS}


def build_chain(rounds: list[dict], run_id: str, method: str, config_hash: str, cfg: LedgerCfg) -> list[dict]:
    chain, prev = [], GENESIS_PREV
    for i, rd in enumerate(rounds):
        records = [audit_record(c) for c in rd["clients"]]
        blk = build_block(i, prev, rd, records, run_id, method, config_hash, cfg)
        blk["round_fields"] = {f: rd[f] for f in ROUND_FIELDS}
        chain.append(blk)
        prev = blk["block_hash"]
    return chain


def from_p5_run(run_dir: Path, cfg: LedgerCfg) -> dict:
    """Read a completed P5 run and build its ledger. Ground truth is NOT read.

    `run["p5_source"]` is written as a project-relative path derived from the run's own metadata, never from the
    absolute path this process happened to read, so the ledger bytes do not depend on where the repository sits.
    """
    rounds_doc = json.loads((run_dir / "rounds.json").read_text())
    meta = json.loads((run_dir / "meta.json").read_text())
    if rounds_doc["run_id"] != meta["run_id"]:
        raise ValueError("rounds.json and meta.json disagree about run_id")
    chain = build_chain(rounds_doc["rounds"], meta["run_id"], meta["method"], meta["config_hash"], cfg)
    return {"schema": cfg.schema, "kind": "simulated hash-linked blockchain ledger",
            "not_a_claim": ["decentralisation", "consensus", "Byzantine fault tolerance",
                            "production blockchain security", "protection against an operator who controls the "
                            "whole storage and execution environment"],
            "provides": ["integrity", "auditability", "tamper evidence", "traceability",
                         "configuration binding"],
            "run": {"run_id": meta["run_id"], "set": meta["set"], "setting": meta["setting"],
                    "method": meta["method"], "scenario": meta["scenario"], "role": meta["role"],
                    "num_clients": meta["num_clients"], "partition": meta["partition"], "seed": meta["seed"],
                    "attacker_fraction": meta["attacker_fraction"], "reference": meta["reference"],
                    "rounds": len(rounds_doc["rounds"]), "config_hash": meta["config_hash"],
                    "aggregation": meta["aggregation"],
                    "final_global_model_sha256": meta["final_global_model_sha256"],
                    "canonical_client_order": meta["canonical_client_order"],
                    "p5_source": f"results/p5/runs/{meta['set']}/{meta['run_id']}"},
            "difficulty": cfg.difficulty, "pow_rule": f"block_hash starts with {cfg.difficulty} hex zeros",
            "block_fields": list(BLOCK_FIELDS), "record_fields": list(RECORD_FIELDS),
            "aggregate_fields": list(AGGREGATE_FIELDS),
            "genesis_previous_hash": GENESIS_PREV, "blocks": chain}


def verify_block(blk: dict, rd_fields: dict | None, difficulty: int, expected_config_hash: str | None) -> dict:
    """Recompute every hash of one block and report each check separately."""
    rd = {**(rd_fields or blk.get("round_fields", {})), "clients": blk["records"]}
    checks = {}
    checks["records_digest"] = blk["records_digest"] == digest(blk["records"])
    checks["merkle_root"] = blk["merkle_root"] == merkle_root(blk["records"])
    try:
        checks["aggregate_hash"] = blk["aggregate_hash"] == aggregate_hash(rd)
    except KeyError:
        checks["aggregate_hash"] = None                   # round fields absent: cannot be recomputed
    checks["block_hash"] = blk["block_hash"] == block_hash(blk)
    checks["pow"] = meets_difficulty(blk["block_hash"], difficulty)
    checks["difficulty"] = blk["difficulty"] == difficulty
    checks["timestamp_logical"] = blk["timestamp_logical"] == logical_timestamp(blk["run_id"], blk["round"])
    checks["config_hash"] = None if expected_config_hash is None else blk["config_hash"] == expected_config_hash
    reasons = []
    if not checks["records_digest"]:
        reasons.append("invalid_records_digest")
    if not checks["merkle_root"]:
        reasons.append("invalid_merkle")
    if checks["aggregate_hash"] is False:
        reasons.append("invalid_aggregate")
    if not (checks["block_hash"] and checks["difficulty"] and checks["timestamp_logical"]):
        reasons.append("invalid_block")
    if not checks["pow"]:
        reasons.append("invalid_pow")
    if checks["config_hash"] is False:
        reasons.append("invalid_config_hash")
    return {"index": blk["index"], "round": blk["round"], "checks": checks, "valid": not reasons,
            "reasons": reasons}


def verify_chain(ledger: dict, expected_config_hash: str | None = None, difficulty: int | None = None) -> dict:
    """Structured verification: per-block integrity, chain linkage, configuration binding and proof of work."""
    blocks = ledger["blocks"]
    diff = ledger["difficulty"] if difficulty is None else difficulty
    exp_cfg = ledger["run"]["config_hash"] if expected_config_hash is None else expected_config_hash
    per_block = [verify_block(b, b.get("round_fields"), diff, exp_cfg) for b in blocks]
    links, broken = [], []
    for i, b in enumerate(blocks):
        want = GENESIS_PREV if i == 0 else blocks[i - 1]["block_hash"]
        ok = b["previous_hash"] == want
        links.append({"index": b["index"], "previous_hash_matches": ok,
                      "expected_previous_hash": want, "recorded_previous_hash": b["previous_hash"]})
        if not ok:
            broken.append(b["index"])
    indices_ok = [b["index"] for b in blocks] == list(range(len(blocks)))
    rounds_ok = [b["round"] for b in blocks] == [b["index"] + 1 for b in blocks]
    status = sorted({r for pb in per_block for r in pb["reasons"]})
    if broken or not indices_ok or not rounds_ok:
        status = sorted(set(status) | {"broken_chain"})
    valid = not status
    first_bad = next((pb["index"] for pb in per_block if not pb["valid"]), None)
    if broken:
        first_bad = min(broken) if first_bad is None else min(first_bad, min(broken))
    return {"schema": ledger["schema"], "run_id": ledger["run"]["run_id"], "method": ledger["run"]["method"],
            "chain_length": len(blocks), "difficulty": diff, "expected_config_hash": exp_cfg,
            "valid": valid, "status": [STATUS_VALID] if valid else status,
            "status_codes_possible": list(STATUS_CODES),
            "first_invalid_block": first_bad, "broken_links_at": broken,
            "block_indices_sequential": indices_ok, "round_numbers_sequential": rounds_ok,
            "latest_block_hash": blocks[-1]["block_hash"] if blocks else None,
            "blocks": per_block, "links": links}


def summary(ledger: dict, verification: dict) -> dict:
    """Small machine-readable header for a future dashboard; no result value is recomputed here."""
    blocks = ledger["blocks"]
    last = blocks[-1] if blocks else {}
    return {"schema": ledger["schema"], "kind": ledger["kind"], "run": ledger["run"],
            "chain_length": len(blocks), "difficulty": ledger["difficulty"], "pow_rule": ledger["pow_rule"],
            "genesis_previous_hash": ledger["genesis_previous_hash"],
            "latest_block": {k: last.get(k) for k in ("index", "round", "timestamp_logical", "previous_hash",
                                                      "merkle_root", "aggregate_hash", "config_hash", "nonce",
                                                      "block_hash")},
            "verification": {"valid": verification["valid"], "status": verification["status"],
                             "first_invalid_block": verification["first_invalid_block"]},
            "blocks": [{k: b[k] for k in ("index", "round", "timestamp_logical", "previous_hash", "merkle_root",
                                          "aggregate_hash", "nonce", "block_hash")}
                       | {"clients": len(b["records"]),
                          "excluded": b["round_fields"]["excluded"],
                          "fallback_previous_model": b["round_fields"]["fallback_previous_model"]}
                       for b in blocks],
            "provides": ledger["provides"], "not_a_claim": ledger["not_a_claim"]}
