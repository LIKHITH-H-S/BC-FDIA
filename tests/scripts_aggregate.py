"""Import shim so the tests can reach scripts/aggregate_eval_metrics.py helpers by name."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "aggregate_eval_metrics", Path(__file__).resolve().parents[1] / "scripts/aggregate_eval_metrics.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

record_confusion = _mod.record_confusion
metrics_from_counts = _mod.metrics_from_counts
