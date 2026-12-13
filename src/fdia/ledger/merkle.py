"""Deterministic Merkle tree over a round's client records (P6).

Construction (fixed; domain-separated so a leaf can never be mistaken for an internal node):

  leaf_i          = SHA256(b"\\x00" || canonical_bytes(record_i))        in the given record order
  internal(l, r)  = SHA256(b"\\x01" || bytes.fromhex(l) || bytes.fromhex(r))
  level step      pairs are taken left to right: (0,1), (2,3), ...
  odd level       the last unpaired node is PROMOTED UNCHANGED to the next level. It is not duplicated, so the
                  "duplicate last leaf" ambiguity (two different leaf lists sharing a root) cannot arise.
  one record      the root is that single leaf hash - no internal hashing is performed.
  no records      the root is SHA256(b"\\x02" || b"empty"), a fixed sentinel. In this project every round has
                  K >= 5 client records, so the empty case never occurs in a real ledger; it is defined only so
                  the function is total.

Record order is NOT sorted: it is the P5 canonical client order, which is audited content. Two rounds whose
records differ only in order therefore have different roots, which is intended.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .canonical import canonical_bytes

LEAF_PREFIX, NODE_PREFIX, EMPTY_PREFIX = b"\x00", b"\x01", b"\x02"
EMPTY_ROOT = hashlib.sha256(EMPTY_PREFIX + b"empty").hexdigest()


def leaf_hash(record: Any) -> str:
    return hashlib.sha256(LEAF_PREFIX + canonical_bytes(record)).hexdigest()


def node_hash(left: str, right: str) -> str:
    return hashlib.sha256(NODE_PREFIX + bytes.fromhex(left) + bytes.fromhex(right)).hexdigest()


def merkle_levels(records: list) -> list[list[str]]:
    """All tree levels, leaves first; the last level holds the single root (or is empty for no records)."""
    if not records:
        return []
    level = [leaf_hash(r) for r in records]
    levels = [level]
    while len(level) > 1:
        nxt = [node_hash(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])                       # promote the unpaired node unchanged
        level = nxt
        levels.append(level)
    return levels


def merkle_root(records: list) -> str:
    levels = merkle_levels(records)
    return EMPTY_ROOT if not levels else levels[-1][0]
