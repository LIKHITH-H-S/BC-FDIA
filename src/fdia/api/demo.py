"""P9 demonstration endpoints — the interactive demo/inference path, separate from the stored research path.

These routes let an examiner enter smart-grid measurements for a few clients and watch the validated pipeline
process them. They are the only place in the API where a computation is started rather than an artifact read,
and they are deliberately fenced off from the research surface:

  * nothing is written under ``results/`` — every demonstration run lives in memory for the life of the
    process and disappears with it,
  * a demonstration run is never added to the P5 index, never given a P5 run id or config hash, and never
    appears in any /api/evaluation response,
  * every response carries ``stored_as_research_result: false`` and the demonstration run id prefix ``demo_``,
  * the trust, coordination, GNN, decision, aggregation and ledger-record logic is the validated
    implementation, reached through ``fdia.pipeline.p9_demo``; this module contains none of it,
  * the examiner supplies measurements only. There is no attacker selection and no ground truth on this
    path: the pipeline decides which clients to trust, and its decision is what is served.

Routes:
  GET  /api/demo/config                 feature list, frozen nominal ranges, allowed client counts, stages
  POST /api/demo/run                    start a demonstration run; returns a token immediately
  GET  /api/demo/runs/{token}/status    progress while it runs (round i of n)
  GET  /api/demo/runs/{token}           the finished run
  GET  /api/demo/runs/{token}/trust     trust view
  GET  /api/demo/runs/{token}/gnn       graph + GNN probabilities
  GET  /api/demo/runs/{token}/aggregation  weight table
  GET  /api/demo/runs/{token}/rounds    round list
  GET  /api/demo/runs/{token}/rounds/{round}  one round record
  GET  /api/demo/runs/{token}/ledger    blocks built from this run, with the P6 verifier's own result
  GET  /api/demo/runs/{token}/ledger/tamper   the P6 tamper demonstration on this run's own chain
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..pipeline.p9_demo import DemoRunner, demo_config
from .store import public, register_served_root

DEMO_LABEL = ("Demonstration run — produced from the measurements entered on this page by the validated "
              "pipeline. Not a stored P5 experiment and not part of any reported result.")


class DemoRequest(BaseModel):
    """One demonstration request: measurements only.

    `measurements` maps a client id to feature name -> value. Any value is accepted: a reading outside the
    nominal range is a measurement warning, never a rejection and never a verdict. There is deliberately no
    way to tell the system which client is malicious - that is what the pipeline decides.
    """
    num_clients: int = Field(5, ge=2, le=20)
    rounds: int = Field(30, ge=1, le=30)
    seed: int = Field(900, ge=900, le=999)          # the reserved live-demo seed range
    measurements: dict[str, dict[str, float]] = Field(default_factory=dict)


def _done(runner: DemoRunner, token: str) -> dict:
    job = runner.get(token)
    if job is None:
        raise HTTPException(404, "that demonstration run is no longer held in this process - it may have "
                                 "been replaced by newer runs. Start a new one from Client input.")
    if job.status == "failed":
        raise HTTPException(400, f"the demonstration run failed: {job.error}")
    if job.status != "done":
        raise HTTPException(409, {"message": "the demonstration run is still in progress",
                                  "progress": job.progress()})
    return job.result


def build_router(root: Path, prepared_fn, models_fn) -> tuple[APIRouter, DemoRunner]:
    """Every response below is passed through `public()`, so a calibration or model path is served
    project-relative and no absolute filesystem path ever leaves the process."""
    """Router plus the runner that owns the in-memory jobs. `prepared_fn`/`models_fn` are lazy so that
    importing the API does not load the dataset or the GNN weights."""
    register_served_root(root)
    router = APIRouter(prefix="/api/demo", tags=["demonstration"])
    runner = DemoRunner(root, prepared_fn, models_fn)

    @router.get("/config")
    def config():
        cfg = demo_config(root)
        return public({**cfg, "label": DEMO_LABEL, "stored_as_research_result": False})

    @router.post("/run")
    def start(body: DemoRequest):
        cfg = demo_config(root)
        if body.num_clients not in cfg["calibration_available_for"]:
            raise HTTPException(422, f"this installation can demonstrate "
                                     f"{cfg['calibration_available_for']} clients, not {body.num_clients}; "
                                     f"the calibration artifact for that client count is not present")
        unknown = sorted({f for m in body.measurements.values() for f in m} - set(cfg["features"]))
        if unknown:
            raise HTTPException(422, f"not model features: {unknown}")
        # Measurement values are deliberately NOT validated against the nominal range: an out-of-range
        # reading is allowed, and is reported as a warning by /runs/{token}, never refused here.
        try:
            job = runner.submit(body.num_clients, body.rounds, body.seed, body.measurements)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return public({**job.progress(), "label": DEMO_LABEL, "stored_as_research_result": False})

    @router.get("/runs/{token}/status")
    def status(token: str):
        job = runner.get(token)
        if job is None:
            raise HTTPException(404, f"no demonstration run {token} in this process")
        return public({**job.progress(), "label": DEMO_LABEL, "stored_as_research_result": False})

    @router.get("/runs/{token}")
    def result(token: str):
        r = _done(runner, token)
        return public({k: v for k, v in r.items() if k not in ("rounds_detail", "graph_rounds")} | {
            "label": DEMO_LABEL, "rounds_available": len(r["rounds_detail"])})

    @router.get("/runs/{token}/trust")
    def trust(token: str):
        r = _done(runner, token)
        series = [{"round": rd["round"],
                   "clients": [{k: c.get(k) for k in ("client_id", "trust", "trust_signal", "T_cur", "T_mem",
                                                      "z", "trust_variance", "stability", "reliability",
                                                      "status", "excluded")}
                               for c in rd["clients"]]}
                  for rd in r["rounds_detail"]]
        return public({"label": DEMO_LABEL, "run_id": r["run_id"], "calibration": r["calibration"],
                "client_ids": r["canonical_client_order"], "clients": r["clients"], "rounds": series,
                "voltage_assessments": r["voltage_assessments"],
                "voltage_reference": r["voltage_reference"],
                "measurement_provenance": r["measurement_provenance"],
                "status_vocabulary": r["final"]["status_vocabulary"]})

    @router.get("/runs/{token}/gnn")
    def gnn(token: str):
        r = _done(runner, token)
        return public({"label": DEMO_LABEL, "run_id": r["run_id"], "gnn": r["gnn"],
                "graph": r["graph"], "graph_rounds": r["graph_rounds"],
                "graph_min_similarity": r["graph_min_similarity"],
                "graph_similarity_source": r["graph_similarity_source"],
                "graph_top_k_rule": r["graph_top_k_rule"],
                "similarity_threshold": r["similarity_threshold"],
                "coordination_groups": r["coordination_groups"],
                "clients": [{k: c.get(k) for k in ("client_id", "trust", "p_malicious", "coordination",
                                                   "status", "excluded", "gnn_variant",
                                                   "voltage", "measurement_assessment",
                                                   "measurement_label")}
                            for c in r["clients"]],
                "status_vocabulary": r["final"]["status_vocabulary"]})

    @router.get("/runs/{token}/aggregation")
    def aggregation(token: str):
        r = _done(runner, token)
        last = r["rounds_detail"][-1]
        return public({"label": DEMO_LABEL, "run_id": r["run_id"], "round": last["round"],
                "rule": "S_k = T_k * (1 - p_k); alpha_k = S_k / sum_j S_j",
                "epsilon": 1e-12,
                "fallback_previous_model": last["fallback_previous_model"],
                "eligible": last["eligible"], "excluded": last["excluded"],
                "clients": [{k: c.get(k) for k in ("client_id", "n_k", "n_effective", "trust", "p_malicious",
                                                   "S_k", "alpha_k", "a_k", "weight", "status", "excluded",
                                                   "exclusion_reasons", "voltage",
                                                   "measurement_assessment", "measurement_label")}
                            for c in r["clients"]],
                "global_model_sha256": r["final"]["global_model_sha256"],
                "fallback_rounds": r["final"]["fallback_rounds"]})

    @router.get("/runs/{token}/rounds")
    def rounds(token: str):
        r = _done(runner, token)
        return public({"label": DEMO_LABEL, "run_id": r["run_id"], "rounds": [
            {"round": rd["round"], "eligible": len(rd["eligible"]), "excluded": rd["excluded"],
             "fallback_previous_model": rd["fallback_previous_model"],
             "similarity_threshold": rd["similarity_threshold"],
             "global_sha256_after": rd["global_sha256_after"]} for rd in r["rounds_detail"]]})

    @router.get("/runs/{token}/rounds/{rnd}")
    def one_round(token: str, rnd: int):
        r = _done(runner, token)
        for rd in r["rounds_detail"]:
            if rd["round"] == rnd:
                return public({"label": DEMO_LABEL, **rd})
        raise HTTPException(404, f"round {rnd} is not in this demonstration run")

    @router.get("/runs/{token}/ledger")
    def ledger(token: str):
        """Blocks built from this demonstration run with the P6 builder, then checked by the P6 verifier.
        Built in memory; nothing is written, and results/p6 is not touched."""
        from ..ledger.block import GENESIS_PREV, LedgerCfg
        from ..ledger.chain import build_chain, verify_chain

        r = _done(runner, token)
        cfg = LedgerCfg.from_yaml(root / "config/ledger.yaml")
        # A demonstration run has no P5 config hash, so its own run id binds the chain instead. Stated in
        # `config_hash_source` so nobody mistakes it for a stored experiment's hash.
        blocks = build_chain(r["rounds_detail"], r["run_id"], r["method"], r["run_id"], cfg)
        chain = {"schema": cfg.schema, "kind": "simulated hash-linked blockchain ledger",
                 "not_a_claim": ["decentralisation", "consensus", "Byzantine fault tolerance",
                                 "production blockchain security"],
                 "provides": ["integrity", "auditability", "tamper evidence", "traceability"],
                 "run": {"run_id": r["run_id"], "method": r["method"], "num_clients": r["num_clients"],
                         "rounds": len(blocks), "config_hash": r["run_id"],
                         "config_hash_source": "demonstration run id; a demo run has no P5 config hash",
                         "final_global_model_sha256": r["final"]["global_model_sha256"],
                         "canonical_client_order": r["canonical_client_order"]},
                 "difficulty": cfg.difficulty,
                 "pow_rule": f"block_hash starts with {cfg.difficulty} hex zeros",
                 "genesis_previous_hash": GENESIS_PREV, "blocks": blocks}
        return public({"label": DEMO_LABEL, **chain, "verification": verify_chain(chain),
                       "note": "built from this demonstration run with the P6 implementation; held in "
                               "memory, never written to disk, and not part of results/p6"})

    @router.get("/runs/{token}/ledger/tamper")
    def ledger_tamper(token: str, block: Optional[int] = None):
        """The P6 tamper demonstration run against this demonstration run's own chain."""
        from ..ledger.tamper import demonstrate

        led = ledger(token)
        chain = {k: v for k, v in led.items() if k not in ("label", "verification", "note")}
        n = len(chain["blocks"])
        idx = n // 2 if block is None else int(block)
        if not 0 <= idx < n:
            raise HTTPException(404, f"block {idx} is not in this demonstration ledger (0..{n - 1})")
        from ..ledger.block import LedgerCfg
        cfg = LedgerCfg.from_yaml(root / "config/ledger.yaml")
        return public({"label": DEMO_LABEL, "run_id": led["run"]["run_id"],
                       **demonstrate(chain, cfg, block_number=idx)})

    return router, runner
