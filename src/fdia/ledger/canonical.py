"""Canonical serialization for the simulated hash-linked blockchain ledger (P6).

Every hash in the ledger is taken over bytes produced by `canonical_bytes`, so the rules below are the ledger's
definition of "the same contents". They are fixed and must not change once a ledger has been published.

  1 Encoding      UTF-8, `ensure_ascii=True`, so the bytes contain no non-ASCII escapes to disagree about.
  2 Separators    `(",", ":")` - no insignificant whitespace.
  3 Mapping keys  sorted lexicographically (`sort_keys=True`); keys must be strings.
  4 List order    PRESERVED, never sorted. Client records keep the P5 canonical client order, which is itself
                  audited content (reordering clients is a change the ledger must detect).
  5 Integers      written as integers; booleans as true/false. `True`/`1` and `False`/`0` stay distinct because
                  Python's json writes bools before ints.
  6 Floats        Python's shortest round-trip repr (what `json.dumps` emits). -0.0 is normalised to 0.0.
                  NaN and +/-Inf are rejected: they have no canonical JSON form.
  7 None          written as null.
  8 Nesting       rules 1-7 applied recursively; no other type is accepted (numpy scalars must be converted by
                  the caller, which the P5 writer already did when it wrote rounds.json).
  9 Timestamps    no wall-clock value ever enters a hashed structure. The only time-like field is
                  `timestamp_logical`, derived from the run id and the round number (see block.py).

`digest(obj)` = SHA-256 hex of `canonical_bytes(obj)`. Domain-separated digests live in merkle.py and block.py.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

_ALLOWED = (dict, list, tuple, str, bool, int, float, type(None))


def normalise(obj: Any) -> Any:
    """Recursively check types and normalise floats; returns a json-ready structure."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float cannot be serialised canonically: {obj!r}")
        return 0.0 if obj == 0.0 else obj          # collapses -0.0 to 0.0
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"mapping keys must be strings, got {type(k).__name__}")
            out[k] = normalise(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [normalise(v) for v in obj]
    raise TypeError(f"{type(obj).__name__} is not canonically serialisable")


def canonical_json(obj: Any) -> str:
    return json.dumps(normalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def canonical_bytes(obj: Any) -> bytes:
    return canonical_json(obj).encode("utf-8")


def digest(obj: Any) -> str:
    """SHA-256 hex of the canonical bytes of `obj`."""
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
