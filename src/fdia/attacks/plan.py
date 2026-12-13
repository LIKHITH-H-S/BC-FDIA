"""Attack plan: who attacks, with which primitive, parameters and schedule.

Selection and parameters depend only on the attack seed stream, never on data_seed.
The plan is owned by the attack module; detection modules never receive it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from ..config import PRIMITIVES, Config, client_id, resolve_num_attackers
from ..seeding import rng
from . import primitives as P
from .injector import AttackSpace

# Sub-stream labels inside the attack stream (identifiers, not parameters).
SEL, GROUP, SOLO, ROUND_DATA, ROUND_JITTER = 1, 2, 3, 4, 5


@dataclass
class AttackerSpec:
    client_id: str
    attack_type: str
    base_primitive: Optional[str]
    primitive: str
    group_id: Optional[str]
    behaviour: str                 # "always" | "on_off"
    p_on: Optional[int]
    p_off: Optional[int]
    phase: Optional[int]
    start_round: int
    end_round: int
    params: dict                   # attacker-level parameters (shared within a group)
    jitter: float

    def is_active(self, r: int) -> bool:
        if not self.start_round <= r <= self.end_round:
            return False
        if self.behaviour == "always":
            return True
        period = self.p_on + self.p_off
        return (r - self.start_round - self.phase) % period < self.p_on

    def schedule(self) -> dict:
        return {"behaviour": self.behaviour, "p_on": self.p_on, "p_off": self.p_off, "phase": self.phase,
                "start_round": self.start_round, "end_round": self.end_round}


@dataclass
class AttackPlan:
    client_ids: list[str]
    rounds: int
    mode: str
    poison_assembly: str
    beta_poison: float
    attackers: dict[str, AttackerSpec] = field(default_factory=dict)

    def is_malicious(self, cid: str) -> bool:
        return cid in self.attackers

    def is_active(self, cid: str, r: int) -> bool:
        return cid in self.attackers and self.attackers[cid].is_active(r)

    def active_rounds(self, cid: str) -> list[int]:
        return [r for r in range(1, self.rounds + 1) if self.is_active(cid, r)]


def _attacker_params(primitive: str, g: np.random.Generator, space: AttackSpace, cfg: Config) -> dict:
    a = cfg.attack
    if primitive == "scaling":
        return P.draw_scaling(g, a.scaling)
    if primitive == "additive":
        mode = a.additive.mode
        mu, sigma = (a.additive.mu, a.additive.sigma) if mode == "relative" else (a.additive.raw_mu, a.additive.raw_sigma)
        return {"mode": mode, "mu": mu, "sigma": sigma}
    if primitive == "stealthy":
        out = {"eta": a.stealthy.eta, "direction": a.stealthy.direction, "delta_mode": a.stealthy.poison_delta}
        if a.stealthy.poison_delta == "per_attacker":
            out["delta"] = P.draw_stealthy(g, (), space.width, a.stealthy)["delta"].tolist()
        return out
    raise ValueError(primitive)


def _phase(g: np.random.Generator, period: int, phase_cfg) -> int:
    return int(g.integers(0, period)) if phase_cfg == "random" else int(phase_cfg) % period


def build_plan(cfg: Config, attack_seed: int, space: AttackSpace) -> AttackPlan:
    a, k = cfg.attack, cfg.fl.num_clients
    ids = [client_id(i) for i in range(k)]
    end = a.end_round if a.end_round is not None else cfg.fl.rounds
    plan = AttackPlan(ids, cfg.fl.rounds, a.mode, a.poison_assembly, a.beta_poison)
    n = resolve_num_attackers(a, k)
    if a.type == "none" or n == 0:
        return plan
    if a.attacker_ids is not None:
        chosen = list(a.attacker_ids)
    else:
        chosen = [ids[i] for i in rng(attack_seed, SEL).permutation(k)[:n]]
    period = a.on_off.p_on + a.on_off.p_off

    if a.type == "coordinated":
        gs = a.coordinated.group_size or n
        for gi in range(len(chosen) // gs):
            members = chosen[gi * gs:(gi + 1) * gs]
            g = rng(attack_seed, GROUP, gi)
            params = _attacker_params(a.base_primitive, g, space, cfg)    # one draw shared by the group
            on_off = a.coordinated.on_off
            phase = _phase(g, period, a.on_off.phase) if on_off else None
            for cid in members:
                plan.attackers[cid] = AttackerSpec(
                    cid, a.type, a.base_primitive, a.base_primitive, f"g{gi}",
                    "on_off" if on_off else "always",
                    a.on_off.p_on if on_off else None, a.on_off.p_off if on_off else None, phase,
                    a.start_round, end, dict(params), a.coordinated.jitter)
        return plan

    for cid in chosen:
        g = rng(attack_seed, SOLO, ids.index(cid))
        if a.type == "mixed":
            prim = str(g.choice(PRIMITIVES))
        else:
            prim = a.primitive_for_type()
        on_off = a.type == "on_off"
        phase = _phase(g, period, a.on_off.phase) if on_off else None
        plan.attackers[cid] = AttackerSpec(
            cid, a.type, a.base_primitive if a.type in ("on_off", "mixed") else prim, prim, None,
            "on_off" if on_off else "always",
            a.on_off.p_on if on_off else None, a.on_off.p_off if on_off else None, phase,
            a.start_round, end, _attacker_params(prim, g, space, cfg), 0.0)
    return plan


def spec_dict(spec: AttackerSpec) -> dict:
    return asdict(spec)
