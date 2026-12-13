"""Block construction for the simulated hash-linked blockchain ledger (P6).

One FL round -> one block. Block fields (the approved schema, spec "Area 8 - Blockchain"):

  index              0-based position in the chain; block i carries FL round i+1
  timestamp_logical  "<run_id>#r<round:03d>" - a LOGICAL stamp derived from the run id and the round number.
                     No wall-clock value is used anywhere in a hashed structure (reproducibility rule).
  previous_hash      block_hash of block i-1; GENESIS_PREV (64 zeros) for block 0
  records            the round's per-client audit records, in P5 canonical client order
  merkle_root        merkle.merkle_root(records)
  aggregate_hash     digest of the round's aggregate-related state (see `aggregate_payload` below)
  config_hash        the P5 run's config_hash, copied from its meta.json - binds the block to one configuration
  nonce              smallest non-negative integer for which block_hash meets the difficulty rule
  difficulty         number of leading hex zeros required of block_hash (configured; 3 in this project)
  block_hash         SHA256(canonical_bytes(block_payload)), where block_payload excludes block_hash itself

`aggregate_payload` - exactly what the aggregate hash covers, so an auditor can verify that the recorded
round-level aggregate state was not altered:
  round, global_sha256_before, global_sha256_after, fallback_previous_model, all_excluded,
  client_ids (canonical order), eligible, excluded, similarity_threshold,
  weights = [[client_id, a_k, weight], ...] in canonical order.
It deliberately excludes wall-clock timings, metric values and any presentation output.

`block_payload` - what block_hash covers:
  index, timestamp_logical, previous_hash, merkle_root, aggregate_hash, config_hash, nonce, difficulty,
  records_digest (= digest of the records list), run_id, method, round, schema.
The records enter through `records_digest` (and through `merkle_root`), not as a second full copy, and
block_hash is never part of its own input, so there is no circular hashing.

Difficulty / nonce - a deliberately lightweight SIMULATION:
  rule      block_hash must start with `difficulty` hex "0" characters
  search    nonce = 0, 1, 2, ... ; the first value satisfying the rule is kept, so the search is deterministic
            and re-mining a block from the same contents always yields the same nonce
  meaning   it costs ~16^difficulty = 4096 hashes per block at difficulty 3: enough to demonstrate the mechanism
            and to make the tamper demo recompute work, nothing more. There is one writer, no network, no
            consensus and no economic cost, so this provides NO Byzantine fault tolerance and NO protection
            against an operator who can rewrite the whole chain. It is tamper EVIDENCE, not tamper proofing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .canonical import digest
from .merkle import merkle_root

SCHEMA = "fdia-p6-ledger-v1"
GENESIS_PREV = "0" * 64
BLOCK_FIELDS = ("index", "timestamp_logical", "previous_hash", "records", "merkle_root", "aggregate_hash",
                "config_hash", "nonce", "difficulty", "block_hash")
AGGREGATE_FIELDS = ("round", "global_sha256_before", "global_sha256_after", "fallback_previous_model",
                    "all_excluded", "client_ids", "eligible", "excluded", "similarity_threshold", "weights")


@dataclass(frozen=True)
class LedgerCfg:
    """Ledger parameters. Kept OUT of the P5 `Config` on purpose: adding a field there would change every
    `config_hash` and so invalidate the stored P5 run ids and results."""
    difficulty: int = 3
    schema: str = SCHEMA
    max_nonce: int = 1 << 24

    @classmethod
    def from_yaml(cls, path) -> "LedgerCfg":
        import yaml
        raw = yaml.safe_load(open(path).read()) or {}
        return cls(**(raw.get("ledger") or {}))


def logical_timestamp(run_id: str, rnd: int) -> str:
    return f"{run_id}#r{rnd:03d}"


def aggregate_payload(rd: dict) -> dict:
    """The deterministic aggregate-related part of a P5 round record."""
    return {"round": rd["round"],
            "global_sha256_before": rd["global_sha256_before"],
            "global_sha256_after": rd["global_sha256_after"],
            "fallback_previous_model": rd["fallback_previous_model"],
            "all_excluded": rd["all_excluded"],
            "client_ids": list(rd["client_ids"]),
            "eligible": list(rd["eligible"]),
            "excluded": list(rd["excluded"]),
            "similarity_threshold": rd["similarity_threshold"],
            "weights": [[c["client_id"], c["a_k"], c["weight"]] for c in rd["clients"]]}


def aggregate_hash(rd: dict) -> str:
    return digest(aggregate_payload(rd))


def block_payload(b: dict) -> dict:
    """Canonical payload hashed into block_hash. Excludes block_hash; binds records via their digest."""
    return {"schema": b["schema"], "index": b["index"], "timestamp_logical": b["timestamp_logical"],
            "previous_hash": b["previous_hash"], "merkle_root": b["merkle_root"],
            "aggregate_hash": b["aggregate_hash"], "config_hash": b["config_hash"], "nonce": b["nonce"],
            "difficulty": b["difficulty"], "records_digest": b["records_digest"],
            "run_id": b["run_id"], "method": b["method"], "round": b["round"]}


def block_hash(b: dict) -> str:
    return digest(block_payload(b))


def meets_difficulty(h: str, difficulty: int) -> bool:
    return h.startswith("0" * difficulty)


def mine(b: dict, cfg: LedgerCfg) -> tuple[int, str]:
    """Smallest nonce >= 0 whose block hash meets the difficulty rule (deterministic search)."""
    for nonce in range(cfg.max_nonce):
        h = block_hash({**b, "nonce": nonce})
        if meets_difficulty(h, cfg.difficulty):
            return nonce, h
    raise RuntimeError(f"no nonce below {cfg.max_nonce} satisfies difficulty {cfg.difficulty}")


def build_block(index: int, previous_hash: str, rd: dict, records: list, run_id: str, method: str,
                config_hash: str, cfg: LedgerCfg) -> dict:
    core = {"schema": cfg.schema, "index": index,
            "timestamp_logical": logical_timestamp(run_id, rd["round"]),
            "previous_hash": previous_hash, "records": records, "records_digest": digest(records),
            "merkle_root": merkle_root(records), "aggregate_hash": aggregate_hash(rd),
            "config_hash": config_hash, "difficulty": cfg.difficulty,
            "run_id": run_id, "method": method, "round": rd["round"]}
    nonce, h = mine(core, cfg)
    return {**core, "nonce": nonce, "block_hash": h}
