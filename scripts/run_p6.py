"""P6: build, verify and tamper-test the simulated hash-linked blockchain ledger over completed P5 runs.

Usage: PYTHONPATH=src python scripts/run_p6.py [--run-dir <p5 run dir> ...] [--no-write]
With no arguments it builds the documented selection (see fdia.pipeline.p6.selection).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdia.ledger.block import LedgerCfg            # noqa: E402
from fdia.pipeline.p6 import run_p6, selection     # noqa: E402


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    cfg = LedgerCfg.from_yaml(ROOT / "config/ledger.yaml")
    dirs = [Path(x) for x in a.run_dir] or selection(ROOT)
    log(f"ledger config: {cfg}")
    log(f"{len(dirs)} P5 runs selected")
    doc = run_p6(ROOT, dirs, cfg, write=not a.no_write, log=log)
    log(f"ledgers={doc['ledgers']} all_valid={doc['all_valid']} "
        f"config_hashes_rederived={doc['all_config_hashes_rederived']} "
        f"tamper_detected={doc['all_tamper_demos_detected']}")
