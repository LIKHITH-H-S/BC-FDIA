"""Machine-readable ground truth, written by the attack module only.

Detection modules (trust, coordination, GNN, aggregation) must never import this module or
read ground_truth.json; only evaluation may, after a run.
"""
from __future__ import annotations

from ..config import Config
from ..coordination.group_size import min_group_size
from .client_data import ClientBase, expected_n_samples, poison_count
from .eval_sets import EvalSet
from .plan import AttackPlan


def _injected_count(plan: AttackPlan, base: ClientBase, r: int) -> int:
    if not plan.is_active(base.client_id, r):
        return 0
    if plan.mode == "conceal_labels":
        return poison_count(len(base.base_idx), plan.beta_poison)
    return len(base.base_idx) + len(base.example_source_idx)


def build_ground_truth(cfg: Config, run_id: str, plan: AttackPlan, bases: dict[str, ClientBase],
                       eval_sets: dict[str, EvalSet], eval_files: dict[str, dict]) -> dict:
    clients = []
    for cid in plan.client_ids:
        spec = plan.attackers.get(cid)
        clients.append({
            "client_id": cid,
            "is_malicious": spec is not None,
            "attack_type": spec.attack_type if spec else "none",
            "base_primitive": spec.base_primitive if spec else None,
            "primitive": spec.primitive if spec else None,
            "group_id": spec.group_id if spec else None,
            "schedule": spec.schedule() if spec else None,
            "params": spec.params if spec else {},
            "jitter": spec.jitter if spec else 0.0,
            "active_rounds": plan.active_rounds(cid),
            "n_base_records": int(len(bases[cid].base_idx)),
            "n_labelled_examples": int(len(bases[cid].example_source_idx)),
        })
    rounds = []
    for r in range(1, plan.rounds + 1):
        rounds.append({"round": r, "clients": [{
            "client_id": cid,
            "active": plan.is_active(cid, r),
            "injected_count": _injected_count(plan, bases[cid], r),
            "label_concealment": plan.is_active(cid, r) and plan.mode == "conceal_labels",
            "n_samples": expected_n_samples(bases[cid], plan.is_active(cid, r), plan),
        } for cid in plan.client_ids]})
    m_min = min_group_size(len(plan.client_ids), cfg.coordination)
    groups = []
    for gid in sorted({s.group_id for s in plan.attackers.values() if s.group_id}):
        members = sorted(c for c, s in plan.attackers.items() if s.group_id == gid)
        groups.append({"group_id": gid, "members": members, "size": len(members),
                       "group_size_min": m_min, "meets_group_size_rule": len(members) >= m_min,
                       "condition": "coordinated" if len(members) >= m_min else "small_group"})
    eval_records = {}
    for name, es in eval_sets.items():
        eval_records[name] = {
            "full_parameters_file": eval_files[name]["ground_truth_file"],
            "full_parameters_sha256": eval_files[name]["ground_truth_sha256"],
            "records": [{
                "record_id": g["record_id"], "source_split": g["source_split"],
                "base_row_index": g["base_row_index"], "origin": g["origin"],
                "original_record_id": g["original_record_id"],
                "is_independent_sample": g["is_independent_sample"], "y": g["y"],
                "primitive": g["primitive"], "in_balanced_subset": g["in_balanced_subset"],
                "params": _summary(g["params"]),
            } for g in es.ground_truth],
        }
    return {
        "schema_version": cfg.schema_version,
        "run_id": run_id,
        "wording": cfg.wording,
        "visibility": "evaluation only; never read by trust, coordination, GNN or aggregation",
        "attack": cfg.attack.model_dump(mode="json"),
        "poisoning_mode": plan.mode,
        "poison_assembly": plan.poison_assembly,
        "group_size_rule": {"formula": "max(group_min, ceil(log_base K))", "log_base": cfg.coordination.group_log_base,
                            "group_min": cfg.coordination.group_min, "K": len(plan.client_ids), "group_size_min": m_min},
        "groups": groups,
        "clients": clients,
        "rounds": rounds,
        "eval_records": eval_records,
    }


def _summary(params: dict | None) -> dict | None:
    """Scalar parameters inline; per-feature vectors live in the referenced eval ground-truth file."""
    if params is None:
        return None
    return {k: v for k, v in params.items() if not isinstance(v, list)}
