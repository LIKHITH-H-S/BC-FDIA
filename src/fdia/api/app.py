"""Read-only FastAPI adapter over the generated P5 and P6 artifacts (P7).

Every response value is read from a stored artifact and passed through unchanged. This layer computes no metric,
trains nothing, and has no write endpoint: the only POST is /api/whatif, which recomputes aggregation weights for
a hypothetical input, returns them labelled, and stores nothing.

Routes (all GET unless noted):
  /api/health                                    service and artifact availability
  /api/runs                                      paginated, filterable P5 run index (2,570 rows)
  /api/runs/facets                               distinct values for the filter controls
  /api/runs/{set}/{run_id}                       run context: meta, metrics, ledger availability
  /api/runs/{set}/{run_id}/rounds                round list (summary per round)
  /api/runs/{set}/{run_id}/rounds/{round}        one full round record (the workflow stages)
  /api/runs/{set}/{run_id}/clients               per-client series across rounds
  /api/runs/{set}/{run_id}/clients/{client_id}   one client's round-by-round history
  /api/runs/{set}/{run_id}/trust                 trust series (T_cur, T_mem, z, variance, stability, reliability)
  /api/runs/{set}/{run_id}/coordination          per-round graph, groups, indicators
  /api/runs/{set}/{run_id}/gnn                   p_k per client per round plus that run's GNN metrics
  /api/runs/{set}/{run_id}/aggregation           decision and weight table per round
  /api/runs/{set}/{run_id}/ledger                P6 ledger summary (+ ?block= for one block)
  /api/runs/{set}/{run_id}/ledger/verification   the P6 verifier's stored structured result
  /api/runs/{set}/{run_id}/ledger/tamper         the P6 tamper demonstration
  /api/runs/{set}/{run_id}/ground_truth          evaluation-only labels, served under this name alone
  /api/evaluation/summary|methods|scenarios|partitions|scale|shifted|ablation|sensitivity|gnn|coordination|paired
  /api/evaluation/export/{name}.csv              the stored analysis CSV, streamed unchanged
  /api/calibration                               calibration provenance
  POST /api/whatif                               hypothetical re-weighting, never persisted
  /api/demo/*                                    P9 demonstration path (see fdia.api.demo): the one place a
                                                 computation is started rather than an artifact read. Demo
                                                 runs live in memory, are never written under results/, and
                                                 never enter the P5 index or any evaluation response.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .demo import build_router as build_demo_router
from .store import LEDGER_FILES, NotFound, SETS, Store, public
from .whatif import WHATIF_LABEL, whatif_round

ROOT = Path(__file__).resolve().parents[3]
EXPORTS = ("comparison_main", "comparison_shifted", "comparison_scale", "comparison_majority", "comparison_loo",
           "comparison_sensitivity", "method_summary", "paired", "degradation", "attack_impact_main",
           "sensitivity_table", "attack_impact_scale")
MISSING = "Not available for this experiment"


def _err(e: NotFound):
    return HTTPException(status_code=404, detail=str(e))


class WhatIf(BaseModel):
    """A hypothetical input for /api/whatif. Nothing here is ever written to an artifact."""
    set_name: str = Field(alias="set")
    run_id: str
    round: int
    p_malicious: dict[str, float] = {}
    trust: dict[str, float] = {}
    force_excluded: list[str] = []
    force_included: list[str] = []
    model_config = {"populate_by_name": True}


def create_app(root: Path = ROOT, serve_dashboards: bool = False) -> FastAPI:
    store = Store(root)
    app = FastAPI(title="FDIA-TAFL dashboards API", version="1.0",
                  description="Read-only adapter over the generated P5 experiment and P6 ledger artifacts. "
                              "FDIA detection under controlled/simulated attack scenarios on the supplied "
                              "smart-grid dataset.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
    app.state.store = store

    # ---------------------------------------------------------------- P9 demonstration path
    # The dataset and the GNN weights are loaded on the first demonstration run, not at import time, so the
    # read-only research surface starts as quickly as it did before P9.
    _lazy: dict = {}

    def _prepared():
        if "prepared" not in _lazy:
            from ..pipeline.p0 import prepare
            from ..config import load_config
            _lazy["prepared"] = prepare(load_config(root / "config/default.yaml"), root, write=False)
        return _lazy["prepared"]

    def _models():
        # The demonstration runs the finalized architecture's client-level GNN, which loads its own
        # 3-feature model inside build_components. The earlier 12-feature model is then not loaded at
        # all on this path, rather than loaded and ignored.
        if "models" not in _lazy:
            from ..pipeline.p9_demo import DEMO_CLIENT_GNN
            if DEMO_CLIENT_GNN:
                _lazy["models"] = None
            else:
                from ..pipeline.p4 import load_models
                _lazy["models"] = load_models(root / "results/p4/gnn")
        return _lazy["models"]

    demo_router, demo_runner = build_demo_router(root, _prepared, _models)
    app.include_router(demo_router)
    app.state.demo = demo_runner

    def ctx(set_name: str, run_id: str) -> dict:
        """The run identity every dashboard page shows."""
        row = store.run_row(set_name, run_id)
        out = {"run_id": row["run_id"], "set": row["set"], "setting": row["setting"], "method": row["method"],
               "scenario": row["scenario"], "K": row["K"], "partition": row["partition"], "seed": row["seed"],
               "fraction": row["fraction"], "role": row["role"], "reference": row["reference"],
               "config_hash": row["config_hash"], "final_model_sha256": row["final_model_sha256"],
               "files_available": store.has_run_files(set_name, run_id),
               "ledger_available": store.has_ledger(set_name, run_id)}
        # The attacker count is a ground-truth quantity, so it is deliberately NOT part of the run context that
        # every detector page carries; it is served only by the /ground_truth endpoint, under its own label.
        if out["files_available"]:
            m = store.run_file(set_name, run_id, "meta")
            out |= {"rounds": len(store.run_file(set_name, run_id, "rounds")["rounds"]),
                    "aggregation": m["aggregation"], "method_spec": m["method_spec"],
                    "trust_parameters": m["trust_parameters"],
                    "coordination_parameters": m["coordination_parameters"],
                    "calibration": m["calibration"], "gnn": m.get("gnn"),
                    "canonical_client_order": m["canonical_client_order"]}
        return public(out)

    # ---------------------------------------------------------------- service
    @app.get("/api/health")
    def health():
        idx = store.index()
        p6 = store.p6_index()
        return {"status": "ok", "read_only": True, "root": "results/",
                "demo_path": {"available": True, "prefix": "/api/demo",
                              "writes_to_results": False,
                              "note": "interactive demonstration runs; held in memory and never stored as "
                                      "a research result"},
                "p5_runs_indexed": len(idx), "p5_sets": sorted({r["set"] for r in idx}),
                "p5_runs_with_files": sum(store.has_run_files(r["set"], r["run_id"]) for r in idx),
                "p6_ledgers": (p6 or {}).get("ledgers", 0),
                "p6_all_valid": (p6 or {}).get("all_valid"),
                "analysis_available": (store.p5 / "analysis/summary.json").exists(),
                "wording": "FDIA detection under controlled/simulated attack scenarios on the supplied "
                           "smart-grid dataset",
                "ledger_wording": "tamper-evident simulated hash-linked blockchain ledger "
                                  "(not a production or decentralized blockchain)"}

    # ---------------------------------------------------------------- run index
    @app.get("/api/runs")
    def runs(set_name: Optional[str] = Query(None, alias="set"), method: Optional[str] = None,
             scenario: Optional[str] = None, K: Optional[int] = None, partition: Optional[str] = None,
             seed: Optional[int] = None, reference: Optional[str] = None, setting: Optional[str] = None,
             fraction: Optional[float] = None, with_files: Optional[bool] = None,
             limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
             sort: str = Query("run_id")):
        rows = store.index()
        f = {"set": set_name, "method": method, "scenario": scenario, "K": K, "partition": partition,
             "seed": seed, "reference": reference, "setting": setting}
        for k, v in f.items():
            if v is not None:
                rows = [r for r in rows if r[k] == v]
        if fraction is not None:
            rows = [r for r in rows if r["fraction"] == fraction]
        if with_files is not None:
            rows = [r for r in rows if store.has_run_files(r["set"], r["run_id"]) == with_files]
        key = sort if sort in (rows[0] if rows else {}) else "run_id"
        rows = sorted(rows, key=lambda r: (r["set"], str(r[key]), r["run_id"]))
        page = rows[offset:offset + limit]
        slim = ("run_id", "set", "setting", "method", "scenario", "K", "partition", "seed", "fraction",
                "reference", "role", "config_hash", "num_attackers", "client_f1", "honest_fpr", "record_f1",
                "asr", "attacker_weight_share", "attacker_detection_rate")
        return {"total": len(rows), "offset": offset, "limit": limit, "sort": key,
                "runs": [{k: r.get(k) for k in slim} | {"files_available": store.has_run_files(r["set"], r["run_id"]),
                                                        "ledger_available": store.has_ledger(r["set"], r["run_id"])}
                         for r in page]}

    @app.get("/api/runs/facets")
    def facets():
        rows = store.index()

        def vals(k):
            """Numbers sort numerically (so K is 5, 10, 20), everything else lexicographically."""
            v = {r[k] for r in rows if r[k] is not None}
            numeric = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            return sorted(v) if numeric else sorted(v, key=str)
        return {k: vals(k) for k in ("set", "method", "scenario", "K", "partition", "seed", "fraction",
                                     "reference", "setting", "role")}

    # ---------------------------------------------------------------- one run
    @app.get("/api/runs/{set_name}/{run_id}")
    def run_detail(set_name: str, run_id: str):
        try:
            out = {"context": ctx(set_name, run_id), "index_row": public(store.run_row(set_name, run_id))}
            try:
                out["metrics"] = public(store.run_file(set_name, run_id, "metrics"))
            except NotFound:
                out["metrics"] = None
                out["metrics_note"] = MISSING
            if store.has_ledger(set_name, run_id):
                s = store.ledger_file(set_name, run_id, "summary")
                out["ledger"] = {"chain_length": s["chain_length"], "difficulty": s["difficulty"],
                                 "latest_block": s["latest_block"], "verification": s["verification"],
                                 "tamper_detection": s["tamper_detection"]}
            else:
                out["ledger"] = None
                out["ledger_note"] = MISSING
            return out
        except NotFound as e:
            raise _err(e)

    def _rounds(set_name: str, run_id: str) -> list[dict]:
        return store.run_file(set_name, run_id, "rounds")["rounds"]

    @app.get("/api/runs/{set_name}/{run_id}/rounds")
    def rounds(set_name: str, run_id: str):
        try:
            rds = _rounds(set_name, run_id)
            led = store.ledger_file(set_name, run_id, "summary") if store.has_ledger(set_name, run_id) else None
            blocks = {b["round"]: b for b in (led or {}).get("blocks", [])}
            return {"context": ctx(set_name, run_id), "rounds": [
                {"round": r["round"], "global_sha256_before": r["global_sha256_before"],
                 "global_sha256_after": r["global_sha256_after"],
                 "fallback_previous_model": r["fallback_previous_model"], "all_excluded": r["all_excluded"],
                 "similarity_threshold": r["similarity_threshold"],
                 "eligible": r["eligible"], "excluded": r["excluded"],
                 "coordinated_groups": sum(g["coordinated"] for g in r["coordination_groups"]),
                 "dense_groups": len(r["coordination_groups"]),
                 "ledger_block_hash": blocks.get(r["round"], {}).get("block_hash"),
                 "ledger_block_index": blocks.get(r["round"], {}).get("index")}
                for r in rds]}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/rounds/{rnd}")
    def round_detail(set_name: str, run_id: str, rnd: int):
        try:
            rds = _rounds(set_name, run_id)
            rd = next((r for r in rds if r["round"] == rnd), None)
            if rd is None:
                raise NotFound(f"round {rnd} is not in this run")
            c = ctx(set_name, run_id)
            led = None
            if store.has_ledger(set_name, run_id):
                s = store.ledger_file(set_name, run_id, "summary")
                led = next((b for b in s["blocks"] if b["round"] == rnd), None)
            spec = c.get("method_spec") or {}
            stages = [
                {"stage": 1, "name": "Local training", "applies": True,
                 "detail": {"clients": len(rd["clients"]), "n_k": {x["client_id"]: x["n_k"] for x in rd["clients"]},
                            "n_effective": {x["client_id"]: x["n_effective"] for x in rd["clients"]}}},
                {"stage": 2, "name": "Update collection", "applies": True,
                 "detail": {"update_sha256": {x["client_id"]: x["update_sha256"] for x in rd["clients"]},
                            "global_sha256_before": rd["global_sha256_before"]}},
                {"stage": 3, "name": "Canonical client order", "applies": True,
                 "detail": {"order": rd["client_ids"],
                            "rule": "fixed at round 1 by sha256 of each round-1 update, ties by client id"}},
                {"stage": 4, "name": "Server reference", "applies": c["reference"] == "server",
                 "detail": {"reference": c["reference"],
                            "note": "median of the received updates" if c["reference"] == "median" else
                                    "server update trained on 50 validation records (majority-mode experiment)"}},
                {"stage": 5, "name": "Trust", "applies": bool(spec.get("trust")),
                 "detail": {"engine": spec.get("trust"), "signal": spec.get("signal"),
                            "clients": {x["client_id"]: {k: x[k] for k in ("T", "T_cur", "T_mem", "z",
                                                                           "trust_variance", "stability",
                                                                           "reliability", "trust")}
                                        for x in rd["clients"]}}},
                {"stage": 6, "name": "Coordination", "applies": any(x["coordination"] for x in rd["clients"]),
                 "detail": {"similarity_threshold": rd["similarity_threshold"],
                            "groups": rd["coordination_groups"],
                            "indicators": {x["client_id"]: x["coordination"] for x in rd["clients"]},
                            "used_for_exclusion": bool(spec.get("coordination"))}},
                {"stage": 7, "name": "GNN inference", "applies": spec.get("gnn") is not None,
                 "detail": {"variant": next((x["gnn_variant"] for x in rd["clients"]), None),
                            "p_thr": (c.get("gnn") or {}).get("p_thr"),
                            "p_malicious": {x["client_id"]: x["p_malicious"] for x in rd["clients"]}}},
                {"stage": 8, "name": "Decision", "applies": True,
                 "detail": {"excluded": rd["excluded"], "eligible": rd["eligible"],
                            "status": {x["client_id"]: x["status"] for x in rd["clients"]},
                            "reasons": {x["client_id"]: x["exclusion_reasons"] for x in rd["clients"]}}},
                {"stage": 9, "name": "Aggregation", "applies": True,
                 "detail": {"weights": {x["client_id"]: x["weight"] for x in rd["clients"]},
                            "a_k": {x["client_id"]: x["a_k"] for x in rd["clients"]},
                            "fallback_previous_model": rd["fallback_previous_model"],
                            "global_sha256_after": rd["global_sha256_after"]}},
                {"stage": 10, "name": "Ledger recording", "applies": led is not None,
                 "detail": led or {"note": MISSING}},
            ]
            return {"context": c, "round": public(rd), "stages": public(stages), "ledger_block": led,
                    "ground_truth_note": "Ground truth - evaluation only. It is not an input to any stage above "
                                         "and is served separately at /ground_truth."}
        except NotFound as e:
            raise _err(e)

    def _series(set_name: str, run_id: str, keys: tuple) -> dict:
        rds = _rounds(set_name, run_id)
        out = {}
        for rd in rds:
            for x in rd["clients"]:
                out.setdefault(x["client_id"], []).append(
                    {"round": rd["round"], "excluded": x["excluded"], "status": x["status"],
                     **{k: x[k] for k in keys}})
        return out

    @app.get("/api/runs/{set_name}/{run_id}/clients")
    def clients(set_name: str, run_id: str):
        try:
            rds = _rounds(set_name, run_id)
            per = {}
            for rd in rds:
                for x in rd["clients"]:
                    e = per.setdefault(x["client_id"], {"client_id": x["client_id"], "rounds": 0,
                                                        "rounds_excluded": 0, "reasons": {},
                                                        "statuses": {}, "n_k": x["n_k"]})
                    e["rounds"] += 1
                    e["rounds_excluded"] += int(x["excluded"])
                    e["statuses"][x["status"]] = e["statuses"].get(x["status"], 0) + 1
                    for r in x["exclusion_reasons"]:
                        e["reasons"][r] = e["reasons"].get(r, 0) + 1
            return {"context": ctx(set_name, run_id), "clients": [per[c] for c in rds[0]["client_ids"]]}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/clients/{client_id}")
    def client_detail(set_name: str, run_id: str, client_id: str):
        try:
            rds = _rounds(set_name, run_id)
            hist = []
            for rd in rds:
                x = next((c for c in rd["clients"] if c["client_id"] == client_id), None)
                if x is None:
                    raise NotFound(f"client {client_id} is not in this run")
                hist.append({"round": rd["round"], **x})
            return {"context": ctx(set_name, run_id), "client_id": client_id, "history": public(hist)}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/trust")
    def trust(set_name: str, run_id: str):
        try:
            c = ctx(set_name, run_id)
            m = store.run_file(set_name, run_id, "metrics")
            return {"context": c, "trust_signal_used": (c.get("method_spec") or {}).get("signal"),
                    "thresholds": (c.get("calibration") or {}).get("trust"),
                    "series": _series(set_name, run_id,
                                      ("T", "T_cur", "T_mem", "z", "trust_variance", "stability", "reliability")),
                    "summary": m["client_level"].get("trust"),
                    "note": "stored values; the dashboard computes no trust"}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/coordination")
    def coordination(set_name: str, run_id: str):
        try:
            c = ctx(set_name, run_id)
            rds = _rounds(set_name, run_id)
            m = store.run_file(set_name, run_id, "metrics")
            flagged = sum(g["coordinated"] for rd in rds for g in rd["coordination_groups"])
            return {"context": c, "parameters": c.get("coordination_parameters"),
                    "thresholds": (c.get("calibration") or {}).get("coordination"),
                    "detector_ran": any(x["coordination"] for rd in rds for x in rd["clients"]),
                    "used_for_exclusion": bool((c.get("method_spec") or {}).get("coordination")),
                    "coordinated_groups_flagged": flagged,
                    "no_coordinated_group_detected": flagged == 0,
                    "rounds": [{"round": rd["round"], "similarity_threshold": rd["similarity_threshold"],
                                "groups": rd["coordination_groups"],
                                "indicators": {x["client_id"]: x["coordination"] for x in rd["clients"]}}
                               for rd in rds],
                    "metrics": m.get("coordination"),
                    "finding": "Coordination produced no final coordinated exclusion in this run; across the "
                               "whole P5 matrix it produced none at all. This is an experimental result, "
                               "reported as measured."}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/gnn")
    def gnn(set_name: str, run_id: str):
        try:
            c = ctx(set_name, run_id)
            m = store.run_file(set_name, run_id, "metrics")
            spec = c.get("method_spec") or {}
            if spec.get("gnn") is None:
                return {"context": c, "applies": False, "note": f"{c['method']} uses no GNN. {MISSING}"}
            g = c.get("gnn") or {}
            return {"context": c, "applies": True, "variant": g.get("variant"), "p_thr": g.get("p_thr"),
                    "p_susp": g.get("p_susp"), "p_thr_selected_on": g.get("p_thr_selected_on"),
                    "coordination_features": ("zeroed (G7)" if g.get("variant") == "G7"
                                              else "actual P3 coordination indicators (G8)"),
                    "model_sha256": g.get("model_sha256"), "scaler_sha256": g.get("scaler_sha256"),
                    "series": _series(set_name, run_id, ("p_malicious",)),
                    "metrics": m.get("gnn"),
                    "note": "p_thr was selected on validation seeds in P4 and is unchanged here"}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/aggregation")
    def aggregation(set_name: str, run_id: str):
        try:
            c = ctx(set_name, run_id)
            rds = _rounds(set_name, run_id)
            rule = {"M1": "weight_k = n_k / sum_j n_j  (standard FedAvg)",
                    "M2": "weight_k = T_k * n_k / sum_j (T_j * n_j)  (rule A, raw 1/(1+d) trust)"}.get(
                        c["method"],
                        "a_k = 1[k eligible] * n_effective_k * trust_k * (1 - p_k); "
                        "weight_k = a_k / sum_j a_j  (rule C)")
            return {"context": c, "rule": rule, "rule_name": "FedAvg" if c["method"] == "M1" else
                    ("rule A" if c["method"] == "M2" else "rule C"),
                    "ordering": "score -> decision -> aggregation: every update is scored before it can "
                                "influence the aggregate of its own round",
                    "n_samples_cap_factor": (c.get("trust_parameters") or {}).get("n_samples_cap_factor"),
                    "rounds": [{"round": rd["round"], "fallback_previous_model": rd["fallback_previous_model"],
                                "all_excluded": rd["all_excluded"],
                                "global_sha256_before": rd["global_sha256_before"],
                                "global_sha256_after": rd["global_sha256_after"],
                                "clients": [{k: x[k] for k in ("client_id", "n_k", "n_effective", "trust",
                                                               "T_mem", "p_malicious", "excluded",
                                                               "exclusion_reasons", "a_k", "weight", "status")}
                                            for x in rd["clients"]]}
                               for rd in rds]}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/ground_truth")
    def ground_truth(set_name: str, run_id: str):
        try:
            gt = store.run_file(set_name, run_id, "ground_truth")
            return {"context": ctx(set_name, run_id),
                    "label": "Ground truth - evaluation only",
                    "visibility": gt["visibility"],
                    "attackers": [c["client_id"] for c in gt["clients"] if c["is_malicious"]],
                    "groups": gt["groups"], "clients": gt["clients"],
                    "active_rounds": {c["client_id"]: c["active_rounds"] for c in gt["clients"]}}
        except NotFound as e:
            raise _err(e)

    # ---------------------------------------------------------------- ledger
    @app.get("/api/runs/{set_name}/{run_id}/ledger")
    def ledger(set_name: str, run_id: str, block: Optional[int] = None):
        try:
            s = store.ledger_file(set_name, run_id, "summary")
            out = {"context": ctx(set_name, run_id), "kind": s["kind"],
                   "wording": "tamper-evident simulated hash-linked blockchain ledger",
                   "chain_length": s["chain_length"], "difficulty": s["difficulty"], "pow_rule": s["pow_rule"],
                   "genesis_previous_hash": s["genesis_previous_hash"], "latest_block": s["latest_block"],
                   "verification": s["verification"], "provides": s["provides"],
                   "not_a_claim": s["not_a_claim"], "blocks": s["blocks"]}
            if block is not None:
                full = store.ledger_file(set_name, run_id, "ledger")
                b = next((x for x in full["blocks"] if x["index"] == block), None)
                if b is None:
                    raise NotFound(f"block {block} is not in this ledger")
                out["block"] = public(b)
            return public(out)
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/ledger/verification")
    def ledger_verification(set_name: str, run_id: str):
        try:
            return public({"context": ctx(set_name, run_id),
                           "source": "results/p6/<set>/<run_id>/ledger/verification.json "
                                     "(produced by fdia.ledger.chain.verify_chain)",
                           "verification": store.ledger_file(set_name, run_id, "verification")})
        except NotFound as e:
            raise _err(e)

    @app.get("/api/runs/{set_name}/{run_id}/ledger/tamper")
    def ledger_tamper(set_name: str, run_id: str):
        try:
            return public({"context": ctx(set_name, run_id),
                           "wording": "tamper-evident simulated hash-linked blockchain ledger",
                           "tamper_demo": store.ledger_file(set_name, run_id, "tamper_demo")})
        except NotFound as e:
            raise _err(e)

    @app.get("/api/ledgers")
    def ledgers():
        idx = store.p6_index()
        if idx is None:
            raise HTTPException(404, MISSING)
        return public(idx)

    # ---------------------------------------------------------------- evaluation
    def _csv(name: str):
        try:
            return store.analysis_csv(name)
        except NotFound as e:
            raise _err(e)

    # ---------------------------------------------------------------- final research evaluation (P17)
    # The two routes the final research dashboard reads, and the only ones it is permitted to read.
    # They serve the frozen 312-configuration four-method experiment and nothing else: no P5 run, no
    # P14 aggregate, no M1-M8 ladder value, no 12-feature GNN output passes through here.
    @app.get("/api/evaluation/final")
    def evaluation_final():
        """The frozen P17 experiment's evidence, as generated by scripts/aggregate_p17_dashboard.py.

        Every figure is read from that payload unchanged. This route computes no metric, reruns
        nothing and touches no experiment artifact. The payload carries its own provenance stanza and
        the explicit list of evidence the frozen experiment does not contain.
        """
        f = root / "results/p17/dashboard/final_evidence.json"
        if not f.is_file():
            raise HTTPException(404, "the final evidence payload has not been generated; run "
                                     "PYTHONPATH=src python scripts/aggregate_p17_dashboard.py")
        return public(json.loads(f.read_text()))

    @app.get("/api/evaluation/final/run")
    def evaluation_final_run(experiment_id: str = Query(..., min_length=1, max_length=120)):
        """One frozen configuration's stored detail, for the mechanism view.

        Returns that run's per-round client internals, its per-round graph, the four methods' round
        histories and their test scopes, exactly as stored. The experiment id is a query parameter
        rather than a path segment so the dashboards' request paths stay literal.
        """
        safe = experiment_id.replace("/", "").replace("\\", "").replace("..", "")
        if safe != experiment_id:
            raise HTTPException(400, "experiment_id must be a plain run identifier")
        f = root / "results/p17/matrix/runs" / f"{safe}.json"
        if not f.is_file():
            raise HTTPException(404, f"no frozen configuration {safe!r} in the final experiment")
        doc = json.loads(f.read_text())
        proposed = doc["methods"]["proposed"]
        return public({
            "schema": "fdia-p17-final-run-v1",
            "provenance": {"experiment": "P17 frozen 312-configuration experiment",
                           "artifact": f"results/p17/matrix/runs/{safe}.json",
                           "architecture": "final",
                           "excludes": "no P5, P14 or M1-M8 value appears in this response"},
            **{k: doc[k] for k in ("experiment_id", "scenario", "attacker_fraction", "client_count",
                                   "partition", "seed", "attacker_count", "attacker_ids",
                                   "degenerate_configuration", "degenerate_reason", "protocol",
                                   "test_set_sha256", "comparability", "aggregation_validation")},
            "methods": {name: {"method": name, "label": res["label"], "rule": res["rule"],
                               "rounds": res.get("rounds", []), "test": res["test"],
                               "weights_last_round": res.get("weights_last_round"),
                               "ledger": res.get("ledger"),
                               "ledger_note": res.get("ledger_note")}
                        for name, res in doc["methods"].items()},
            "proposed_detail": {
                "client_rounds": proposed.get("client_rounds"),
                "graph_rounds": proposed.get("graph_rounds"),
                "gnn_client_level": proposed.get("gnn_client_level"),
                "clients_last_round": proposed.get("clients_last_round"),
                "graph_last_round": proposed.get("graph_last_round")},
            "unavailable_for_this_run": [
                {"item": "per-round aggregation weights for Standard FedAvg and FedAvg + Trust",
                 "reason": "only the final round's weights are persisted for those methods",
                 "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"},
                {"item": "blockchain ledger",
                 "reason": "no chain is built for a matrix run",
                 "marker": "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"}],
        })

    @app.get("/api/evaluation/metrics")
    def evaluation_metrics():
        """Standard performance metrics for the research evaluation: accuracy, precision, recall, F1 and a
        confusion matrix per method, pooled from the stored run metrics by scripts/aggregate_eval_metrics.py.
        Every figure derives from the stored experiment outputs; nothing is recomputed or invented here.

        This is the HISTORICAL evaluation surface: it is derived from the superseded P5/M8 experiment and
        is not the final research result. The final experiment is served by /api/evaluation/final."""
        f = root / "results/p14/evaluation_metrics.json"
        if not f.is_file():
            raise HTTPException(404, "evaluation metrics have not been aggregated; run "
                                     "scripts/aggregate_eval_metrics.py")
        return public(json.loads(f.read_text()))

    @app.get("/api/evaluation/summary")
    def eval_summary():
        try:
            s = store.analysis_json("summary")
        except NotFound as e:
            raise _err(e)
        repro = None
        try:
            repro = store.analysis_json("repro")
        except NotFound:
            pass
        return {"run_counts": s["run_counts"], "method_summary": s["method_summary"],
                "paired_overall": s["paired_overall"], "loo_paired_overall": s.get("loo_paired_overall"),
                "sensitivity": s.get("sensitivity"), "attack_impact_main": s.get("attack_impact_main"),
                "reproducibility": None if repro is None else
                {"runs_compared": repro["runs_compared"], "all_identical": repro["all_identical"],
                 "excluded_fields": repro["excluded_fields"]},
                "findings": build_findings(store),
                "label": "Experiment results generated by P5; means +/- 95% CI half-width over 5 paired seeds."}

    @app.get("/api/evaluation/methods")
    def eval_methods(cells: Literal["attacked", "clean", "both"] = "both"):
        rows = _csv("method_summary")
        if cells != "both":
            rows = [r for r in rows if r["cells"] == cells]
        return {"source": "results/p5/analysis/method_summary.csv", "cells": cells,
                "metrics_note": "a null value means the metric does not apply to that method "
                                f"({MISSING}); it is never replaced by zero",
                "rows": rows}

    @app.get("/api/evaluation/scenarios")
    def eval_scenarios(set_name: str = Query("main", alias="set"), partition: Optional[str] = None,
                       method: Optional[str] = None, default_fractions_only: bool = True):
        name = {"main": "comparison_main", "shifted": "comparison_shifted", "scale": "comparison_scale",
                "majority": "comparison_majority", "loo": "comparison_loo",
                "sensitivity": "comparison_sensitivity"}.get(set_name)
        if name is None:
            raise HTTPException(400, f"unknown set {set_name}")
        rows = _csv(name)
        defaults = {"B_independent": 0.3, "D_on_off": 0.2, "E_stealthy": 0.3}
        if default_fractions_only:
            rows = [r for r in rows if r["fraction"] is None
                    or defaults.get(r["scenario"]) == r["fraction"]]
        if partition:
            rows = [r for r in rows if r["partition"] == partition]
        if method:
            rows = [r for r in rows if r["method"] == method]
        return {"source": f"results/p5/analysis/{name}.csv", "set": set_name,
                "scenario_labels": SCENARIO_LABELS, "rows": rows,
                "note": "C_coordinated and C_sub are reported separately and never merged"}

    @app.get("/api/evaluation/partitions")
    def eval_partitions():
        rows = _csv("comparison_main")
        return {"source": "results/p5/analysis/comparison_main.csv",
                "non_iid_definition": "Dirichlet(beta=0.5) allocation over the original 'Fault Type' metadata "
                                      "categories; FDIA labels are never used to build the partition",
                "rows": [r for r in rows if r["fraction"] is None or
                         {"B_independent": 0.3, "D_on_off": 0.2, "E_stealthy": 0.3}.get(r["scenario"]) == r["fraction"]]}

    @app.get("/api/evaluation/scale")
    def eval_scale():
        main = [r for r in _csv("comparison_main") if r["partition"] == "iid"]
        return {"sources": ["results/p5/analysis/comparison_main.csv (K=10)",
                            "results/p5/analysis/comparison_scale.csv (K=20)",
                            "results/p5/analysis/comparison_majority.csv (K=5)"],
                "gnn_training_note": "the GNN (G7/G8) was trained once on K=10 graphs in P4 and reused "
                                     "unchanged for K=5 and K=20; it was not retrained per K",
                "K10": main, "K20": _csv("comparison_scale"),
                "K5": [r for r in _csv("comparison_majority") if r["K"] == 5]}

    @app.get("/api/evaluation/shifted")
    def eval_shifted():
        try:
            s = store.analysis_json("summary")
        except NotFound as e:
            raise _err(e)
        return {"label": "Shifted-parameter test (seeds 105-109) - a generalisation test, reported separately "
                         "from the main headline numbers and never merged into them",
                "main_rows": [r for r in _csv("comparison_main")
                              if r["fraction"] is None or
                              {"B_independent": 0.3, "D_on_off": 0.2, "E_stealthy": 0.3}.get(r["scenario"]) == r["fraction"]],
                "shifted_rows": _csv("comparison_shifted"),
                "gnn_main": s.get("gnn_main"), "gnn_shifted": s.get("gnn_shifted"),
                "paired_shifted": s.get("paired_shifted_overall"),
                "shifted_parameters": {"scaling": [1.5, 2.0], "additive_mu": 0.15, "stealthy_eta": 0.10,
                                       "on_off": {"p_on": 2, "p_off": 1}}}

    @app.get("/api/evaluation/ablation")
    def eval_ablation():
        try:
            s = store.analysis_json("summary")
        except NotFound as e:
            raise _err(e)
        return {"source": "results/p5/analysis/loo_paired.json and comparison_loo.csv",
                "design": "each variant is M8 with one component removed, paired on the same seeds and cells",
                "paired": s.get("loo_paired_overall"), "rows": _csv("comparison_loo"),
                "conclusion": build_findings(store)[5]}

    @app.get("/api/evaluation/sensitivity")
    def eval_sensitivity():
        try:
            s = store.analysis_json("summary")
        except NotFound as e:
            raise _err(e)
        return {"source": "results/p5/analysis/sensitivity_table.csv",
                "settings": {"kappa": [2.5, 3.0, 3.5], "persistence_pi": ["2/3", "1.0"],
                             "alpha": [0.5, 0.7, 0.9], "variance_window": ["all", 10], "log_base": [2, "e"]},
                "rows": s.get("sensitivity") or _csv("sensitivity_table"),
                "note": "the main configuration is labelled 'main'; pi = 2/3 and pi = 1 produced identical "
                        "outcomes in this sensitivity set"}

    @app.get("/api/evaluation/gnn")
    def eval_gnn():
        try:
            return store.analysis_json("gnn")
        except NotFound as e:
            raise _err(e)

    @app.get("/api/evaluation/coordination")
    def eval_coordination():
        try:
            return {"source": "results/p5/analysis/coordination.json",
                    "finding": build_findings(store)[1], "rows": store.analysis_json("coordination")}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/evaluation/paired")
    def eval_paired(shifted: bool = False):
        try:
            return {"source": f"results/p5/analysis/paired{'_shifted' if shifted else ''}.json",
                    "test": "Wilcoxon signed-rank over paired (cell, partition, seed); Holm correction over the "
                            "five required comparisons",
                    "pairs": store.analysis_json("paired_shifted" if shifted else "paired")}
        except NotFound as e:
            raise _err(e)

    @app.get("/api/evaluation/findings")
    def eval_findings():
        return {"label": "Experimental findings established by P5, reported as measured; every supporting "
                         "number is read from results/p5/analysis at request time",
                "findings": build_findings(store)}

    @app.get("/api/evaluation/export/{name}.csv")
    def eval_export(name: str):
        if name not in EXPORTS:
            raise HTTPException(404, f"{name} is not an exportable analysis table")
        path = store.p5 / "analysis" / f"{name}.csv"
        if not path.exists():
            raise HTTPException(404, MISSING)
        return StreamingResponse(io.BytesIO(path.read_bytes()), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})

    @app.get("/api/calibration")
    def calibration():
        return {"source": "results/calibration/*.json",
                "note": "honest-only calibration seeds 200-219; no test data",
                "files": store.calibration()}

    # ---------------------------------------------------------------- what-if
    @app.post("/api/whatif")
    def whatif(body: WhatIf):
        try:
            rds = _rounds(body.set_name, body.run_id)
            rd = next((r for r in rds if r["round"] == body.round), None)
            if rd is None:
                raise NotFound(f"round {body.round} is not in this run")
            c = ctx(body.set_name, body.run_id)
            try:
                cal = (c.get("calibration") or {}).get("trust") or {}
                t_min = None
                if cal.get("file"):
                    doc = store._json(store.root / cal["file"]) if Path(cal["file"]).is_absolute() is False \
                        else store._json(Path(cal["file"]))
                    eng = (c.get("method_spec") or {}).get("trust")
                    t_min = ((doc.get("methods") or {}).get(eng) or {}).get("selected", {}).get("T_min")
                res = whatif_round(rd, c["method"], body.p_malicious, body.trust, body.force_excluded,
                                   body.force_included, (c.get("gnn") or {}).get("p_thr"), t_min)
            except KeyError as e:
                raise HTTPException(status_code=400, detail=str(e).strip('"'))
            return {"context": c, "label": WHATIF_LABEL, "persisted": False,
                     "note": "computed from the stored round on request; no stored result, ledger or evaluation "
                             "value is read for writing or changed by this endpoint",
                     **res}
        except NotFound as e:
            raise _err(e)

    # Optionally serve the built dashboards from the same origin, so one command gives a working demo.
    # StaticFiles is read-only and is mounted last so it can never shadow an /api route.
    dist = root / "dashboard/dist"
    if serve_dashboards and dist.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="dashboards")

    return app


def _pair(pairs, pair, metric, key="mean_diff"):
    """One stored paired statistic, or None. Nothing is transcribed by hand."""
    for r in pairs or []:
        if r["pair"] == pair and r["metric"] == metric:
            return r.get(key)
    return None


def _cell(rows, **where):
    for r in rows or []:
        if all(r.get(k) == v for k, v in where.items()):
            return r
    return None


def build_findings(store: Store) -> list[dict]:
    """The P5 findings, each as a claim plus the stored numbers that support it.

    Every number here is read from results/p5/analysis at request time; none is written into this source.
    A finding whose evidence is missing from the analysis is returned with `evidence: null` rather than a
    made-up value.
    """
    try:
        summary = store.analysis_json("summary")
    except NotFound:
        return []
    pairs = summary.get("paired_overall") or []
    loo = summary.get("loo_paired_overall") or []
    gnn = summary.get("gnn_main") or {}
    gnn_s = summary.get("gnn_shifted") or {}
    try:
        coord = store.analysis_json("coordination")
    except NotFound:
        coord = {}
    try:
        main_rows = store.analysis_csv("comparison_main")
        maj_rows = store.analysis_csv("comparison_majority")
        shifted_rows = store.analysis_csv("comparison_shifted")
    except NotFound:
        main_rows = maj_rows = shifted_rows = []

    def ev(**kw):
        return {k: v for k, v in kw.items()}

    m8_m7 = [r for r in pairs if r["pair"] == "M8-M7"]
    c_cell = _cell(main_rows, method="M8", scenario="C_coordinated", partition="iid", fraction=None)
    e_clean = _cell(main_rows, method="M1", scenario="E_stealthy", partition="iid", fraction=0.3)
    f_med = _cell(maj_rows, method="M8", scenario="F_majority", K=10, reference="median")
    f_srv = _cell(maj_rows, method="M8", scenario="F_majority", K=10, reference="server")
    f_m1 = _cell(maj_rows, method="M1", scenario="F_majority", K=10, reference="median")
    flagged = sum(v.get("coordinated_groups_flagged", 0) for v in coord.values()) if coord else None

    return [
        {"claim": "Trust variance/stability improves client-level detection: M5 over M4.",
         "evidence": ev(paired_client_f1_difference=_pair(pairs, "M5-M4", "client_f1"),
                        ci95=_pair(pairs, "M5-M4", "client_f1", "ci95"),
                        wilcoxon_p=_pair(pairs, "M5-M4", "client_f1", "wilcoxon_p"),
                        pairs=_pair(pairs, "M5-M4", "client_f1", "n_pairs"))},
        {"claim": "M6 and M5 are effectively identical, because the coordination detector produced no final "
                  "coordinated exclusion anywhere in the P5 matrix.",
         "evidence": ev(paired_client_f1_difference=_pair(pairs, "M6-M5", "client_f1"),
                        identical_pairs=_pair(pairs, "M6-M5", "client_f1", "ties"),
                        pairs=_pair(pairs, "M6-M5", "client_f1", "n_pairs"),
                        coordinated_groups_flagged_in_main_set=flagged)},
        {"claim": "M7 and M8 improve client-level malicious detection but raise the honest false-positive rate, "
                  "without a significant change in record-level F1.",
         "evidence": ev(m7_vs_m5_client_f1=_pair(pairs, "M7-M5", "client_f1"),
                        m7_vs_m5_honest_fpr=_pair(pairs, "M7-M5", "honest_fpr"),
                        m8_vs_m6_client_f1=_pair(pairs, "M8-M6", "client_f1"),
                        m8_vs_m6_honest_fpr=_pair(pairs, "M8-M6", "honest_fpr"),
                        m7_vs_m5_record_f1=_pair(pairs, "M7-M5", "record_f1"),
                        m7_vs_m5_record_f1_wilcoxon_p=_pair(pairs, "M7-M5", "record_f1", "wilcoxon_p"))},
        {"claim": "M8 was not statistically superior to M7 on any metric tested.",
         "evidence": ev(**{f"{r['metric']}_wilcoxon_p": r.get("wilcoxon_p") for r in m8_m7},
                        smallest_p=min([r["wilcoxon_p"] for r in m8_m7 if r.get("wilcoxon_p") is not None],
                                       default=None))},
        {"claim": "Scenario C remains the hardest case and was not retuned.",
         "evidence": ev(m8_client_f1_iid=(c_cell or {}).get("client_f1"),
                        m8_client_f1_ci95=(c_cell or {}).get("client_f1_ci95"),
                        m8_honest_fpr_iid=(c_cell or {}).get("honest_fpr"),
                        m8_asr_iid=(c_cell or {}).get("asr"),
                        gnn_g8_roc_auc_scenario_c=((gnn.get("M8") or {}).get("C_coordinated") or {})
                        .get("all_rounds", {}).get("roc_auc"))},
        {"claim": "In the leave-one-out set the GNN is the only component with a measurable contribution; "
                  "removing memory, variance or the coordination features changed nothing significantly, and "
                  "removing coordination changed nothing at all.",
         "evidence": ev(without_gnn_client_f1=_pair(loo, "M8-no_gnn-M8", "client_f1"),
                        without_gnn_wilcoxon_p=_pair(loo, "M8-no_gnn-M8", "client_f1", "wilcoxon_p"),
                        without_memory_client_f1=_pair(loo, "M8-no_memory-M8", "client_f1"),
                        without_memory_wilcoxon_p=_pair(loo, "M8-no_memory-M8", "client_f1", "wilcoxon_p"),
                        without_variance_client_f1=_pair(loo, "M8-no_variance-M8", "client_f1"),
                        without_coordination_client_f1=_pair(loo, "M8-no_coordination-M8", "client_f1"),
                        without_coord_features_client_f1=_pair(loo, "M8-no_coord_features-M8", "client_f1"),
                        without_coord_features_wilcoxon_p=_pair(loo, "M8-no_coord_features-M8", "client_f1",
                                                                "wilcoxon_p"))},
        {"claim": "Stealthy attacks have limited impact on the global model because the clean record classifier "
                  "already detects stealthy injections poorly.",
         "evidence": ev(m1_asr_scenario_e_iid=(e_clean or {}).get("asr"),
                        attack_impact_scenario_e=(_cell(summary.get("attack_impact_main"), method="M1",
                                                        scenario="E_stealthy", partition="iid", fraction=0.3)
                                                  or {}).get("attack_impact"),
                        clean_run_asr_same_primitive=(_cell(summary.get("attack_impact_main"), method="M1",
                                                            scenario="E_stealthy", partition="iid", fraction=0.3)
                                                      or {}).get("clean_asr_same_primitive"))},
        {"claim": "Shifted-parameter generalisation is weaker than the main test.",
         "evidence": ev(gnn_g7_roc_auc_main=((gnn.get("M7") or {}).get("overall") or {})
                        .get("all_rounds", {}).get("roc_auc"),
                        gnn_g7_roc_auc_shifted=((gnn_s.get("M7") or {}).get("overall") or {})
                        .get("all_rounds", {}).get("roc_auc"),
                        gnn_g8_roc_auc_main=((gnn.get("M8") or {}).get("overall") or {})
                        .get("all_rounds", {}).get("roc_auc"),
                        gnn_g8_roc_auc_shifted=((gnn_s.get("M8") or {}).get("overall") or {})
                        .get("all_rounds", {}).get("roc_auc"),
                        m8_honest_fpr_shifted_scenario_c=(_cell(shifted_rows, method="M8",
                                                                scenario="C_coordinated", partition="iid")
                                                          or {}).get("honest_fpr"))},
        {"claim": "The majority scenario F needs careful interpretation: with the median reference the colluders "
                  "control the reference, and only the separately reported server-reference experiment detects "
                  "them.",
         "evidence": ev(m1_attacker_weight_median=(f_m1 or {}).get("attacker_weight_share"),
                        m8_attacker_weight_median=(f_med or {}).get("attacker_weight_share"),
                        m8_client_f1_median=(f_med or {}).get("client_f1"),
                        m8_attacker_weight_server=(f_srv or {}).get("attacker_weight_share"),
                        m8_client_f1_server=(f_srv or {}).get("client_f1"))},
    ]


SCENARIO_LABELS = {"clean": "Clean", "A_single": "A Single", "B_independent": "B Independent Multiple",
                   "C_coordinated": "C Coordinated", "C_sub": "C-sub Small Coordinated",
                   "D_on_off": "D On-Off", "E_stealthy": "E Stealthy", "F_majority": "F Majority"}

app = create_app()
