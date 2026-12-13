"""Client datasets: base records + labelled FDIA examples (y=1) + poisoning while active.

Use 1 (labelled examples): honest-style FDIA examples, y = 1.
Use 2 (poisoning): while active, a malicious client falsifies a subset of its own records.
  conceal_labels + replace (main) [CHANGE]: a proportion beta_poison of its base records is
      overwritten by falsified versions labelled y = 0. n_k is unchanged.
  conceal_labels + append (optional sensitivity mode): falsified copies are added; n_k grows.
  falsify_all (D2 comparison): every local record is falsified in place, labels unchanged.

The FL side receives only ClientRoundData (X, y, n_samples). Provenance stays in this module and
feeds ground truth and tests only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Config
from ..data.preprocess import NominalRanges, scale
from ..seeding import rng
from . import primitives as P
from .injector import AttackSpace, inject_per_record
from .plan import ROUND_DATA, ROUND_JITTER, AttackerSpec, AttackPlan


@dataclass(frozen=True)
class ClientRoundData:
    """Everything a client trains on in one round. Deliberately carries no attack information."""
    client_id: str
    round: int
    X: np.ndarray        # scaled features, float32
    y: np.ndarray        # labels, int8
    n_samples: int


@dataclass
class ClientBase:
    client_id: str
    index: int
    base_idx: np.ndarray            # base_row_index values (training split only)
    X_base_raw: np.ndarray
    X_examples_raw: np.ndarray
    example_source_idx: np.ndarray  # base_row_index each example was made from
    example_primitives: list[str]
    example_params: list[dict]


@dataclass
class Provenance:
    source: np.ndarray              # "base" | "example" | "poison" per record
    base_row_index: np.ndarray      # original unique-dataset row each record derives from
    altered: np.ndarray             # bool: record values differ from an unaltered base record
    injected_count: int             # records altered by poisoning this round
    label_concealment: bool


def poison_count(n_base: int, beta: float) -> int:
    return max(1, int(beta * n_base + 0.5))


def build_client_bases(parts: dict[str, np.ndarray], features_raw: np.ndarray, space: AttackSpace,
                       cfg: Config, examples_seed: int) -> dict[str, ClientBase]:
    bases = {}
    prims = cfg.examples.primitives
    for i, (cid, idx) in enumerate(sorted(parts.items())):
        g = rng(examples_seed, i)
        n_ex = int(cfg.examples.rho * len(idx) + 0.5)
        src = np.sort(g.choice(idx, size=n_ex, replace=False)) if n_ex else np.array([], dtype=int)
        chosen = g.choice(prims, size=n_ex) if n_ex else np.array([], dtype=str)
        Xe = features_raw[src].copy()
        params: list[dict] = [{}] * n_ex
        for prim in prims:
            rows = np.where(chosen == prim)[0]
            if rows.size:
                Xe[rows], p = inject_per_record(features_raw[src[rows]], prim, space, g, cfg.attack)
                for r, pr in zip(rows, p):
                    params[r] = pr
        bases[cid] = ClientBase(cid, i, idx, features_raw[idx].copy(), Xe, src, chosen.tolist(), params)
    return bases


def _poison(X: np.ndarray, spec: AttackerSpec, space: AttackSpace, cfg: Config,
            g: np.random.Generator) -> np.ndarray:
    a = cfg.attack
    if spec.primitive == "scaling":
        return P.apply_scaling(X, space.cols, spec.params["s"])
    if spec.primitive == "additive":
        eps = P.draw_additive(g, X.shape[0], space.width, a.additive)["epsilon"]
        return P.apply_additive(X, space.cols, eps)
    if spec.primitive == "stealthy":
        if spec.params["delta_mode"] == "per_attacker":
            delta = np.broadcast_to(np.asarray(spec.params["delta"]), (X.shape[0], space.cols.size))
        else:
            delta = P.draw_stealthy(g, (X.shape[0],), space.width, a.stealthy)["delta"]
        return P.apply_stealthy(X, space.cols, delta, space.lo, space.hi)
    raise ValueError(spec.primitive)


def expected_n_samples(base: ClientBase, active: bool, plan: AttackPlan) -> int:
    """Actual training sample count n_k. Unchanged by attacks except in the optional append mode."""
    n = len(base.base_idx) + len(base.example_source_idx)
    if active and plan.mode == "conceal_labels" and plan.poison_assembly == "append":
        n += poison_count(len(base.base_idx), plan.beta_poison)
    return n


def build_client_round(base: ClientBase, r: int, plan: AttackPlan, space: AttackSpace,
                       ranges: NominalRanges, cfg: Config, attack_seed: int
                       ) -> tuple[ClientRoundData, Provenance]:
    Xb, Xe = base.X_base_raw, base.X_examples_raw
    nb = len(Xb)
    X = np.vstack([Xb, Xe])
    y = np.concatenate([np.zeros(nb, np.int8), np.ones(len(Xe), np.int8)])
    source = np.array(["base"] * nb + ["example"] * len(Xe), dtype=object)
    rows = np.concatenate([base.base_idx, base.example_source_idx]).astype(int)
    altered = np.array([False] * nb + [True] * len(Xe))
    injected, concealed = 0, False

    if plan.is_active(base.client_id, r):
        spec = plan.attackers[base.client_id]
        g = rng(attack_seed, ROUND_DATA, base.index, r)
        gj = rng(attack_seed, ROUND_JITTER, base.index, r)
        if plan.mode == "conceal_labels":
            m = poison_count(nb, plan.beta_poison)
            pick = np.sort(g.choice(nb, size=m, replace=False))
            Xp = _poison(Xb[pick], spec, space, cfg, g)
            Xp = P.apply_jitter(Xp, space.cols, gj, spec.jitter, space.width)
            if plan.poison_assembly == "replace":       # overwrite in place: n_k unchanged [CHANGE]
                X[pick] = Xp
                y[pick] = 0                               # concealed: falsified data labelled normal
                source[pick] = "poison"
                altered[pick] = True
            else:                                         # optional append mode (sensitivity only)
                X = np.vstack([X, Xp])
                y = np.concatenate([y, np.zeros(m, np.int8)])
                source = np.concatenate([source, np.array(["poison"] * m, dtype=object)])
                rows = np.concatenate([rows, base.base_idx[pick]])
                altered = np.concatenate([altered, np.ones(m, bool)])
            injected, concealed = m, True
        else:  # falsify_all: every local record falsified in place, labels unchanged [DOC: D2]
            X = P.apply_jitter(_poison(X, spec, space, cfg, g), space.cols, gj, spec.jitter, space.width)
            altered = np.ones(len(X), bool)
            injected = len(X)

    data = ClientRoundData(base.client_id, r, scale(X, ranges), y, int(len(y)))
    return data, Provenance(source, rows, altered, injected, concealed)
