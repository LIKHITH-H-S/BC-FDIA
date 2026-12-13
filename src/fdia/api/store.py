"""Read-only artifact store for the dashboards (P7).

Everything served comes from files the earlier phases generated:

  results/p5/index/<set>.jsonl                     one flat row per P5 run (2,570 rows)
  results/p5/runs/<set>/<run_id>/meta.json         resolved configuration and provenance of one run
  results/p5/runs/<set>/<run_id>/rounds.json       the per-round records (trust, coordination, GNN, decision, weights)
  results/p5/runs/<set>/<run_id>/metrics.json      that run's record-level, client-level, coordination and GNN metrics
  results/p5/runs/<set>/<run_id>/ground_truth.json evaluation labels - served only under an explicit endpoint
  results/p5/analysis/*.csv|json                   the aggregated comparison, paired, ablation and sensitivity tables
  results/p6/index.json, results/p6/<set>/<run_id>/ledger/*.json   the simulated hash-linked ledger

Rules enforced here:
  * read-only: nothing in this package opens a file for writing;
  * no arbitrary file access: a (set, run_id) pair is served only if it appears in the P5 index, and the resolved
    path must stay inside results/; path separators and traversal in an id are rejected before any file is touched;
  * no private filesystem paths in a response: `_public` strips absolute paths and the local p5_source prefix;
  * no raw model parameters: the stored artifacts contain only SHA-256 digests of updates and global models,
    and nothing here reads the .pt files;
  * values are passed through unchanged - this layer never recomputes, rounds or substitutes a metric, and a
    missing value stays `null` so the UI can say "Not available for this experiment".
"""
from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

SETS = ("main", "shifted", "scale", "majority", "loo", "sensitivity")
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
RUN_FILES = {"meta": "meta.json", "rounds": "rounds.json", "metrics": "metrics.json",
             "ground_truth": "ground_truth.json"}
LEDGER_FILES = {"ledger": "ledger.json", "summary": "ledger_summary.json",
                "verification": "verification.json", "tamper_demo": "tamper_demo.json"}


class NotFound(Exception):
    pass


class Store:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        register_served_root(self.root)
        self.p5 = self.root / "results/p5"
        self.p6 = self.root / "results/p6"

    # ----------------------------------------------------------------- safe file access
    def _safe(self, *parts: str) -> Path:
        for p in parts:
            if not ID_RE.match(p):
                raise NotFound(f"invalid identifier: {p!r}")
        path = (self.root / "results").joinpath(*parts).resolve()
        if not str(path).startswith(str((self.root / "results").resolve())):
            raise NotFound("path outside the results directory")
        return path

    def _json(self, path: Path):
        if not path.exists():
            raise NotFound(f"{path.name} is not available for this experiment")
        return json.loads(path.read_text())

    # ----------------------------------------------------------------- P5 run index
    @lru_cache(maxsize=1)
    def index(self) -> list[dict]:
        rows = []
        for s in SETS:
            f = self.p5 / "index" / f"{s}.jsonl"
            if not f.exists():
                continue
            seen = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    seen[r["run_id"]] = r
            rows.extend(seen.values())
        return rows

    @lru_cache(maxsize=1)
    def _by_id(self) -> dict:
        out = {}
        for r in self.index():
            out.setdefault((r["set"], r["run_id"]), r)
        return out

    def run_row(self, set_name: str, run_id: str) -> dict:
        row = self._by_id().get((set_name, run_id))
        if row is None:
            raise NotFound(f"run {run_id} is not in the {set_name} index")
        return row

    def run_dir(self, set_name: str, run_id: str) -> Path:
        self.run_row(set_name, run_id)                    # must be an indexed run
        d = self._safe("p5", "runs", set_name, run_id)
        if not d.is_dir():
            raise NotFound(f"run files for {run_id} are not available in this copy of the project")
        return d

    def run_file(self, set_name: str, run_id: str, kind: str):
        if kind not in RUN_FILES:
            raise NotFound(f"unknown run file {kind}")
        return self._json(self.run_dir(set_name, run_id) / RUN_FILES[kind])

    def has_run_files(self, set_name: str, run_id: str) -> bool:
        try:
            self.run_dir(set_name, run_id)
            return True
        except NotFound:
            return False

    # ----------------------------------------------------------------- P6 ledger
    @lru_cache(maxsize=1)
    def p6_index(self) -> dict | None:
        f = self.p6 / "index.json"
        return json.loads(f.read_text()) if f.exists() else None

    def ledger_file(self, set_name: str, run_id: str, kind: str):
        if kind not in LEDGER_FILES:
            raise NotFound(f"unknown ledger file {kind}")
        self.run_row(set_name, run_id)
        return self._json(self._safe("p6", set_name, run_id, "ledger", LEDGER_FILES[kind]))

    def has_ledger(self, set_name: str, run_id: str) -> bool:
        try:
            self.ledger_file(set_name, run_id, "summary")
            return True
        except NotFound:
            return False

    # ----------------------------------------------------------------- P5 analysis
    @lru_cache(maxsize=32)
    def analysis_json(self, name: str):
        return self._json(self._safe("p5", "analysis", f"{name}.json"))

    @lru_cache(maxsize=32)
    def analysis_csv(self, name: str) -> list[dict]:
        path = self._safe("p5", "analysis", f"{name}.csv")
        if not path.exists():
            raise NotFound(f"{name}.csv is not available")
        with path.open() as fh:
            return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(fh)]

    @lru_cache(maxsize=1)
    def calibration(self) -> list[dict]:
        out = []
        d = self.root / "results/calibration"
        for f in sorted(d.glob("*.json")) if d.exists() else []:
            doc = json.loads(f.read_text())
            out.append({"file": f.name, "kind": doc.get("kind"),
                        "signature": doc.get("signature") or {"K": doc.get("K"),
                                                               "partition": doc.get("partition")},
                        "seeds": doc.get("seeds"), "uses_test_data": doc.get("uses_test_data", False),
                        "selected": ({m: v["selected"] for m, v in doc["methods"].items()}
                                     if "methods" in doc else
                                     {"density_threshold": doc.get("selected"),
                                      "persistence_pi": (doc.get("persistence") or {}).get("selected")}
                                     if "density" not in doc else
                                     {"density_threshold": doc["density"]["selected"],
                                      "persistence_pi": doc["persistence"]["selected"]})})
        return out


def _num(v: str):
    """CSV cells: empty stays None (never 0), numbers become numbers, everything else stays text."""
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


# Fallback for a path recorded by an earlier phase when the project sat in a directory called fdia-tafl.
_ABS = re.compile(r"(/[^\s\"']*)?/fdia-tafl/")
# Roots actually being served. Registered by Store, so a path is stripped by the directory the API reads
# from rather than by its name: without this, a project in a differently named folder (an examiner's own
# copy, an extracted submission package) served absolute paths recorded in the stored artifacts.
_SERVED_ROOTS: set[str] = set()


def register_served_root(root) -> None:
    r = str(Path(root).resolve())
    if r not in ("", "/"):
        _SERVED_ROOTS.add(r.rstrip("/") + "/")


def public(obj):
    """Strip absolute filesystem paths from anything served."""
    if isinstance(obj, dict):
        return {k: public(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [public(v) for v in obj]
    if isinstance(obj, str):
        out = obj
        for r in sorted(_SERVED_ROOTS, key=len, reverse=True):
            out = out.replace(r, "")
        return _ABS.sub("", out)
    return obj
