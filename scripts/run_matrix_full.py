"""Driver for the full 312-configuration matrix.

This changes no research code. It calls the existing resumable/atomic runner, and if the process
dies on an infrastructure fault it records the exact configuration and error and restarts, which the
existing `completed()` marker makes safe: finished configurations are skipped, never redone, and a
half-written file is never counted. A comparability failure (a research/schema fault) is recorded
and NOT retried, because retrying it deterministically produces the same result and silently
altering anything to make it pass is forbidden.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fdia.pipeline.p17_matrix import (  # noqa: E402
    OUT_DIR, MatrixSpec, aggregate, collect, completed, run_cell, run_matrix, _write_atomic)

MAX_RESTARTS = 5


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    spec = MatrixSpec()
    out = root / OUT_DIR
    run_dir = out / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    total = len(spec.cells())

    # Configurations already on disk when this invocation began: they are resumed, not rerun, and the
    # aggregate must say so.
    pre_existing = sorted(completed(run_dir))
    log = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "configurations": total,
           "resumed_from_existing": pre_existing, "attempts": [], "failures": []}
    started = time.time()

    for attempt in range(1, MAX_RESTARTS + 1):
        done_before = completed(run_dir)
        print(f"\n=== attempt {attempt}: {len(done_before)}/{total} already complete ===", flush=True)
        t0 = time.time()
        try:
            run_matrix(root, spec, resume=True)
        except RuntimeError as exc:
            # The runner's own loud failure: one or more configurations are not comparable. The
            # per-run files were written before the raise, so nothing is lost.
            log["attempts"].append({"attempt": attempt, "outcome": "comparability_failure",
                                   "seconds": time.time() - t0, "error": str(exc)[:4000]})
            log["failures"].append({"kind": "research_or_schema", "retryable": False,
                                    "error": str(exc)[:4000]})
            print(f"COMPARABILITY FAILURE: {exc}", flush=True)
            break
        except Exception as exc:  # noqa: BLE001 - infrastructure fault; record it and restart
            tb = traceback.format_exc()
            done_after = completed(run_dir)
            pending = [c.experiment_id for c in spec.cells() if c.experiment_id not in done_after]
            log["attempts"].append({"attempt": attempt, "outcome": "runtime_error",
                                    "seconds": time.time() - t0,
                                    "completed_after": len(done_after),
                                    "error": f"{type(exc).__name__}: {exc}"[:2000]})
            log["failures"].append({
                "kind": "infrastructure_or_runtime", "retryable": True, "attempt": attempt,
                "first_pending_configuration": pending[0] if pending else None,
                "pending_count": len(pending),
                "error": f"{type(exc).__name__}: {exc}"[:2000], "traceback": tb[-4000:]})
            print(f"RUNTIME ERROR (attempt {attempt}): {type(exc).__name__}: {exc}", flush=True)
            print(tb, flush=True)
            if len(completed(run_dir)) == len(done_before):
                print("no progress on this attempt; not restarting", flush=True)
                break
            continue
        else:
            log["attempts"].append({"attempt": attempt, "outcome": "ok",
                                    "seconds": time.time() - t0})
            break

    done = completed(run_dir)
    # Always leave a consistent aggregate over whatever completed, even after a failure.
    doc = collect(root, spec, pre_existing)
    _write_atomic(out / "matrix_results.json", doc)
    _write_atomic(out / "aggregate_results.json", aggregate(doc))

    log.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "total_seconds": time.time() - started,
                "completed_configurations": len(done),
                "incomplete_configurations": sorted(
                    c.experiment_id for c in spec.cells() if c.experiment_id not in done)})
    _write_atomic(out / "execution_log.json", log)
    print(f"\n=== finished: {len(done)}/{total} complete in "
          f"{log['total_seconds'] / 3600:.2f} h ===", flush=True)
    return 0 if len(done) == total and not log["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
