"""Deterministic tamper demonstration for the simulated hash-linked blockchain ledger (P6).

The approved demonstration (spec Area 8): take a completed ledger, work on a COPY, raise one stored client's
`T_mem` in block 12 to 0.95, and show that verification fails and names the first invalid block. The original
ledger file is never written to.

Three variants are run, because a tampered ledger can fail in three different and equally important ways:

  naive_record_edit          only the stored record changes. The block's records_digest and merkle_root no longer
                             match its records: invalid_records_digest and invalid_merkle at that block. Its
                             block_hash still matches its own header, and every later block still links to the
                             unchanged stored hash - which is exactly why a chain of hashes alone is not enough
                             and every block's contents must be recomputed.
  digests_fixed_not_remined  the attacker also repairs records_digest, merkle_root and aggregate_hash but keeps
                             the old nonce. Those fields are part of the hashed block payload, so the recorded
                             block_hash no longer matches the payload: invalid_block.
  rehashed_block             the attacker also re-mines a valid nonce, so the tampered block verifies in
                             isolation. Its block_hash necessarily changed, so the NEXT block's previous_hash no
                             longer matches: broken_chain, named at the following block. Repairing that would
                             require re-mining every later block, which is the property being demonstrated.

Target selection uses no ground truth: the client is the first EXCLUDED client of that block in canonical order
(a detector output recorded in the block), or the first client if the block excluded nobody.
"""
from __future__ import annotations

import copy

from .block import LedgerCfg, aggregate_hash, block_hash, mine
from .canonical import digest
from .chain import verify_chain
from .merkle import merkle_root

DEFAULT_FIELD, DEFAULT_VALUE, DEFAULT_BLOCK = "T_mem", 0.95, 12


def choose_target(blk: dict) -> str:
    excluded = [c["client_id"] for c in blk["records"] if c["excluded"]]
    return excluded[0] if excluded else blk["records"][0]["client_id"]


def tamper(ledger: dict, block_index: int, client_id: str, field: str, value, cfg: LedgerCfg,
           fix_digests: bool = False, remine: bool = False) -> dict:
    """Return a tampered DEEP COPY of the ledger; the input is not modified."""
    out = copy.deepcopy(ledger)
    blk = out["blocks"][block_index]
    rec = next(c for c in blk["records"] if c["client_id"] == client_id)
    rec[field] = value
    if fix_digests or remine:
        blk["records_digest"] = digest(blk["records"])
        blk["merkle_root"] = merkle_root(blk["records"])
        blk["aggregate_hash"] = aggregate_hash({**blk["round_fields"], "clients": blk["records"]})
    if remine:
        blk["nonce"], blk["block_hash"] = mine({k: v for k, v in blk.items() if k != "block_hash"}, cfg)
    return out


def demonstrate(ledger: dict, cfg: LedgerCfg, block_number: int = DEFAULT_BLOCK, field: str = DEFAULT_FIELD,
                value=DEFAULT_VALUE) -> dict:
    """original -> VALID, each tampered copy -> INVALID with the specific failure named."""
    n = len(ledger["blocks"])
    idx = min(block_number, n) - 1                      # block 12 where the chain is long enough
    blk = ledger["blocks"][idx]
    client = choose_target(blk)
    before = next(c[field] for c in blk["records"] if c["client_id"] == client)
    base = verify_chain(ledger)
    out = {"purpose": "tamper evidence of the simulated hash-linked blockchain ledger",
           "original_ledger_untouched": True,
           "target": {"block_number": idx + 1, "block_index": idx, "round": blk["round"],
                      "client_id": client, "field": field, "value_before": before, "value_after": value,
                      "selection_rule": "first excluded client of that block in canonical order "
                                        "(a recorded detector output; no ground truth is used)"},
           "original": {"verdict": "VALID" if base["valid"] else "INVALID", "valid": base["valid"],
                        "status": base["status"], "chain_length": base["chain_length"],
                        "latest_block_hash": base["latest_block_hash"]},
           "variants": {}}
    for name, flags, expect, desc in (
            ("naive_record_edit", {}, ["invalid_merkle", "invalid_records_digest"],
             "only the stored client record was changed"),
            ("digests_fixed_not_remined", {"fix_digests": True}, ["invalid_block"],
             "the record was changed and its digests repaired, but the block was not re-mined"),
            ("rehashed_block", {"remine": True}, ["broken_chain"],
             "the record was changed, its digests repaired and the block re-mined")):
        t = tamper(ledger, idx, client, field, value, cfg, **flags)
        v = verify_chain(t)
        tb = t["blocks"][idx]
        out["variants"][name] = {
            "description": desc,
            "verdict": "VALID" if v["valid"] else "INVALID", "valid": v["valid"], "status": v["status"],
            "expected_status": expect, "status_as_expected": sorted(v["status"]) == sorted(expect),
            "first_invalid_block": v["first_invalid_block"], "broken_links_at": v["broken_links_at"],
            "failed_checks_at_target_block": {k: val for k, val in v["blocks"][idx]["checks"].items()
                                              if val is False},
            "block_hash_before": blk["block_hash"], "block_hash_after": tb["block_hash"],
            "block_hash_changed": tb["block_hash"] != blk["block_hash"],
            "merkle_root_before": blk["merkle_root"], "merkle_root_after": tb["merkle_root"],
            "nonce_before": blk["nonce"], "nonce_after": tb["nonce"],
            "next_block_previous_hash": (t["blocks"][idx + 1]["previous_hash"] if idx + 1 < n else None),
            "blocks_that_would_need_remining": (n - idx - 1) if flags.get("remine") else 0}
    out["conclusion"] = ("original ledger -> VALID; every tampered copy -> INVALID with the failing check named. "
                         "This is tamper evidence under a single trusted writer, not consensus or tamper "
                         "proofing: an operator who controls the whole chain could re-mine every later block.")
    out["demonstration_complete"] = (out["original"]["valid"]
                                     and all(not v["valid"] and v["status_as_expected"]
                                             for v in out["variants"].values()))
    return out
