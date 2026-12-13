"""Phase P6: build, verify and tamper-test the simulated hash-linked blockchain ledger over completed P5 runs.

P6 adds no detector and changes no P5 result. It reads `results/p5/runs/<set>/<run_id>/{rounds.json, meta.json}`
- the round records the approved pipeline already produced - and writes, per run:

    results/p6/<set>/<run_id>/ledger/ledger.json          the chain (blocks with their audit records)
    results/p6/<set>/<run_id>/ledger/ledger_summary.json  dashboard-ready header and per-block digest list
    results/p6/<set>/<run_id>/ledger/verification.json    structured verification of that chain
    results/p6/<set>/<run_id>/ledger/tamper_demo.json     original VALID vs tampered INVALID, failure named

The `<set>/` level mirrors the established P5 hierarchy (`results/p5/runs/<set>/<run_id>/`) and is necessary, not
cosmetic: a run id is derived from the configuration, so a configuration run in two run sets has ONE run id. Five
such pairs exist (the M8 scenario-F reference runs appear in both `majority` and `loo`), and keying the ledger by
run id alone would make those paths ambiguous.

plus `results/p6/index.json` across the generated ledgers. Ground truth is never read.

Configuration integrity is checked two ways: the ledger's `config_hash` must equal the one recorded by the P5 run,
and - for runs whose matrix job is known - the config is re-derived from the approved matrix definition and its
hash compared, so the chain is bound to the approved configuration rather than only to itself.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..config import config_hash as cfg_hash
from ..io.writer import write_json
from ..ledger.block import LedgerCfg
from ..ledger.chain import from_p5_run, summary, verify_chain
from ..ledger.tamper import demonstrate

LEDGER_FILES = ("ledger.json", "ledger_summary.json", "verification.json", "tamper_demo.json")


def ledger_dir(root: Path, run_id: str, set_name: str) -> Path:
    return root / "results/p6" / set_name / run_id / "ledger"


def rederive_config_hash(root: Path, meta: dict) -> dict:
    """Re-derive the run's config from the approved P5 matrix definition and compare hashes."""
    from .p5_matrix import cal_key, cal_overrides, job_cfg
    job = {"set": meta["set"], "method": meta["method"], "scenario": meta["scenario"], "seed": meta["seed"],
           "K": meta["num_clients"], "partition": meta["partition"], "fraction": meta["attacker_fraction"],
           "role": meta["role"], "reference": meta["reference"], "setting": meta["setting"]}
    if job["scenario"] == "clean" or job["fraction"] in (0.0, None):
        job["fraction"] = None                                  # presets carry their own fraction
    try:
        cfg = job_cfg(root, job, cal_overrides(root, *cal_key(job)))
    except Exception as e:                                       # pragma: no cover - reported, never silent
        return {"checked": False, "reason": f"{type(e).__name__}: {e}"}
    h = cfg_hash(cfg)
    return {"checked": True, "rederived_config_hash": h, "recorded_config_hash": meta["config_hash"],
            "matches": h == meta["config_hash"],
            "source": "config rebuilt from fdia.pipeline.p5_matrix (approved run-set definition)"}


def build_one(root: Path, run_dir: Path, cfg: LedgerCfg, write: bool = True, tamper_block: int = 12) -> dict:
    t0 = time.perf_counter()
    meta = json.loads((run_dir / "meta.json").read_text())
    ledger = from_p5_run(run_dir, cfg)
    ver = verify_chain(ledger)
    ver["configuration_integrity"] = rederive_config_hash(root, meta)
    dem = demonstrate(ledger, cfg, block_number=tamper_block)
    summ = summary(ledger, ver)
    summ["tamper_detection"] = {"demonstrated": dem["demonstration_complete"],
                                "target_block": dem["target"]["block_number"],
                                "variants": {k: {"verdict": v["verdict"], "status": v["status"]}
                                             for k, v in dem["variants"].items()}}
    seconds = time.perf_counter() - t0
    if write:
        d = ledger_dir(root, meta["run_id"], meta["set"])
        write_json(d / "ledger.json", ledger)
        write_json(d / "ledger_summary.json", summ)
        write_json(d / "verification.json", ver)
        write_json(d / "tamper_demo.json", dem)
    return {"run_id": meta["run_id"], "set": meta["set"], "method": meta["method"],
            "scenario": meta["scenario"], "K": meta["num_clients"], "partition": meta["partition"],
            "seed": meta["seed"], "reference": meta["reference"], "setting": meta["setting"],
            "chain_length": ver["chain_length"], "difficulty": ledger["difficulty"],
            "config_hash": ledger["run"]["config_hash"],
            "config_rederived_matches": ver["configuration_integrity"].get("matches"),
            "latest_block_hash": ver["latest_block_hash"], "verification_valid": ver["valid"],
            "verification_status": ver["status"], "tamper_demonstrated": dem["demonstration_complete"],
            "nonces": [b["nonce"] for b in ledger["blocks"]],
            "seconds": seconds,                      # wall-clock: reported here only, never hashed
            "ledger_dir": ledger_dir(root, meta["run_id"], meta["set"]).relative_to(root).as_posix(),
            "_ledger": ledger, "_verification": ver, "_summary": summ, "_tamper": dem}


def selection(root: Path) -> list[Path]:
    """The documented P6 run selection: the primary reference cell for all eight methods, plus four runs that
    exercise the other interesting round shapes. The whole 2,570-run matrix is deliberately NOT duplicated."""
    want = [("main", m, "C_coordinated", "iid", 100, None) for m in
            ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")]
    want += [("main", "M8", "clean", "iid", 100, None),
             ("main", "M8", "D_on_off", "iid", 100, 0.2),
             ("majority", "M8", "F_majority", "iid", 100, "median"),
             ("majority", "M8", "F_majority", "iid", 100, "server")]
    out = []
    for s, method, scenario, part, seed, extra in want:
        for d in sorted((root / "results/p5/runs" / s).glob("*")):
            m = json.loads((d / "meta.json").read_text())
            if (m["method"], m["scenario"], m["partition"], m["seed"]) != (method, scenario, part, seed):
                continue
            if s == "majority" and m["reference"] != extra:
                continue
            if s == "main" and extra is not None and m["attacker_fraction"] != extra:
                continue
            if s == "main" and extra is None and scenario == "D_on_off":
                continue
            if m["num_clients"] != 10:
                continue
            out.append(d)
            break
    return out


def run_p6(root: Path, run_dirs: list[Path], cfg: LedgerCfg, write: bool = True, log=print) -> dict:
    rows = []
    for d in run_dirs:
        r = build_one(root, d, cfg, write=write)
        rows.append({k: v for k, v in r.items() if not k.startswith("_")})
        log(f"  {r['run_id']}: {r['chain_length']} blocks, verification={r['verification_status']}, "
            f"tamper_demonstrated={r['tamper_demonstrated']}, {r['seconds']:.1f}s")
    doc = {"schema": cfg.schema, "kind": "simulated hash-linked blockchain ledger",
           "phase": "P6", "difficulty": cfg.difficulty,
           "ledgers": len(rows), "all_valid": all(r["verification_valid"] for r in rows),
           "all_config_hashes_rederived": all(r["config_rederived_matches"] for r in rows),
           "all_tamper_demos_detected": all(r["tamper_demonstrated"] for r in rows),
           "selection_rule": "M1-M8 on the primary reference cell (C_coordinated, K=10, IID, seed 100) plus "
                             "M8 on clean, M8 on D_on_off (fraction 0.2) and M8 on F_majority with both "
                             "references; the full P5 matrix is not duplicated",
           "files_per_run": list(LEDGER_FILES), "runs": rows}
    if write:
        write_json(root / "results/p6/index.json", doc)
    return doc
