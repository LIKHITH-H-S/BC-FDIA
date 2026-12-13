"""Pydantic-validated YAML configuration.

All experimental values come from YAML (config/default.yaml plus overlays). This module
holds the schema and its consistency rules only, no experimental constants.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PRIMITIVES = ("scaling", "additive", "stealthy")
ATTACK_TYPES = ("none", "scaling", "additive", "stealthy", "mixed", "on_off", "coordinated")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetCfg(_Strict):
    path: str
    sheet: int | str = 0
    expected_rows: int
    expected_columns: int
    expected_unique_rows: int
    dedupe: Literal["keep_first"] = "keep_first"
    feature_columns: list[str]
    drop_columns: list[str]
    metadata_columns: list[str]
    attack_features: Literal["continuous"] | list[str] = "continuous"
    binary_features: list[str] = []

    @model_validator(mode="after")
    def _check(self) -> "DatasetCfg":
        overlap = set(self.feature_columns) & (set(self.drop_columns) | set(self.metadata_columns))
        if overlap:
            raise ValueError(f"columns cannot be both features and dropped/metadata: {overlap}")
        if not set(self.binary_features) <= set(self.feature_columns):
            raise ValueError("binary_features must be a subset of feature_columns")
        if isinstance(self.attack_features, list) and not set(self.attack_features) <= set(self.feature_columns):
            raise ValueError("attack_features must be a subset of feature_columns")
        return self

    def resolved_attack_features(self) -> list[str]:
        if self.attack_features == "continuous":
            return [c for c in self.feature_columns if c not in self.binary_features]
        return list(self.attack_features)


class SplitCfg(_Strict):
    train: int = Field(gt=0)
    val: int = Field(gt=0)
    test: int = Field(gt=0)
    data_seed: int = 0


class ScalingCfg(_Strict):
    method: Literal["minmax_nominal"] = "minmax_nominal"
    ranges_file: str


class PartitionCfg(_Strict):
    mode: Literal["iid", "non_iid"] = "iid"
    dirichlet_beta: float = Field(gt=0)
    dirichlet_key: str
    missing_key_label: str = "None"
    min_samples_per_client: int = Field(ge=1)
    max_resample: int = Field(ge=1)
    allowed_num_clients: list[int]


class ExamplesCfg(_Strict):
    rho: float = Field(ge=0, le=1)
    primitives: list[Literal["scaling", "additive", "stealthy"]]


class EvalSetsCfg(_Strict):
    primitives: list[Literal["scaling", "additive", "stealthy"]]
    balanced_per_primitive: int = Field(ge=1)


class FLCfg(_Strict):
    num_clients: int
    rounds: int = Field(ge=1)
    local_epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    batch_size: int = Field(ge=1)
    optimizer: Literal["adam"] = "adam"                 # approved optimiser; no silent substitution
    model: Literal["mlp"] = "mlp"
    loss: Literal["bce"] = "bce"
    hidden_layers: list[int]
    aggregation: Literal["fedavg"] = "fedavg"           # P1 implements M1 only; later rules are added in P5
    n_samples_cap_factor: float = Field(gt=0)           # used by rule C (P5), not by M1 FedAvg
    participation: float = Field(gt=0, le=1)
    missing_client_policy: Literal["error", "renormalize"] = "error"
    device: Literal["cpu"] = "cpu"                      # CPU keeps runs bit-reproducible
    torch_threads: int = Field(default=1, ge=1)
    save_updates: bool = True
    save_global_models: bool = True

    @model_validator(mode="after")
    def _arch(self) -> "FLCfg":
        if self.hidden_layers != [32, 16]:
            raise ValueError("approved architecture is 15 -> 32 -> 16 -> 1; hidden_layers must be [32, 16]")
        if self.participation != 1.0:
            raise ValueError("partial participation is not part of the approved design (participation = 1.0)")
        return self


class ScalingAttackCfg(_Strict):
    s_lo: float = Field(gt=0)
    s_hi: float = Field(gt=0)

    @model_validator(mode="after")
    def _order(self) -> "ScalingAttackCfg":
        if self.s_lo > self.s_hi:
            raise ValueError("scaling.s_lo must be <= s_hi")
        return self


class AdditiveAttackCfg(_Strict):
    mode: Literal["relative", "raw"] = "relative"
    mu: float
    sigma: float = Field(ge=0)
    raw_mu: float
    raw_sigma: float = Field(ge=0)


class StealthyAttackCfg(_Strict):
    eta: float = Field(gt=0, le=1)
    direction: Optional[Literal["up", "down"]] = None
    poison_delta: Literal["per_attacker", "per_record"] = "per_attacker"


class OnOffCfg(_Strict):
    p_on: int = Field(ge=1)
    p_off: int = Field(ge=0)
    phase: Literal["random"] | int = "random"


class CoordinatedCfg(_Strict):
    group_size: Optional[int] = Field(default=None, ge=2)
    num_groups: int = Field(default=1, ge=1)
    jitter: float = Field(default=0.01, ge=0)
    on_off: bool = False


class AttackCfg(_Strict):
    type: Literal["none", "scaling", "additive", "stealthy", "mixed", "on_off", "coordinated"] = "none"
    base_primitive: Optional[Literal["scaling", "additive", "stealthy", "random_per_attacker"]] = None
    attacker_fraction: float = Field(default=0.0, ge=0, le=1)
    num_attackers: Optional[int] = Field(default=None, ge=0)
    attacker_ids: Optional[list[str]] = None
    mode: Literal["conceal_labels", "falsify_all"] = "conceal_labels"
    # [CHANGE] replace = poisoned versions overwrite a subset of the client's own records (n_k unchanged; main
    # experiments). append = poisoned copies are added (n_k grows); optional sensitivity mode only.
    poison_assembly: Literal["replace", "append"] = "replace"
    beta_poison: float = Field(default=1.0, gt=0, le=1)   # proportion of the client's base records poisoned
    start_round: int = Field(default=1, ge=1)
    end_round: Optional[int] = None
    scaling: ScalingAttackCfg
    additive: AdditiveAttackCfg
    stealthy: StealthyAttackCfg
    on_off: OnOffCfg
    coordinated: CoordinatedCfg

    @model_validator(mode="after")
    def _check(self) -> "AttackCfg":
        if self.type in ("on_off", "coordinated") and self.base_primitive not in PRIMITIVES:
            raise ValueError(f"attack.type={self.type} needs base_primitive in {PRIMITIVES}")
        if self.type == "mixed" and self.base_primitive not in (None, "random_per_attacker"):
            raise ValueError("attack.type=mixed uses base_primitive=random_per_attacker")
        if self.end_round is not None and self.end_round < self.start_round:
            raise ValueError("attack.end_round must be >= start_round")
        return self

    def primitive_for_type(self) -> Optional[str]:
        """Primitive implied by the attack type (None for none; 'random_per_attacker' for mixed)."""
        if self.type == "none":
            return None
        if self.type in PRIMITIVES:
            return self.type
        if self.type == "mixed":
            return "random_per_attacker"
        return self.base_primitive


class CoordinationCfg(_Strict):
    """Coordinated-attack detection (P3, approved specification Area 5). Observer only in P3."""
    group_log_base: Literal[2, 10, "e"] = 2          # [REC] base; rule itself [GUIDE]
    group_min: int = Field(default=2, ge=2)
    kappa: float = Field(default=3.0, gt=0)          # theta_sim = median + kappa * MAD (raw MAD) [CHANGE]
    kappa_sensitivity: list[float] = [2.5, 3.0, 3.5]
    density_candidates: list[float] = [0.70, 0.75, 0.80, 0.85]   # [GUIDE] range 0.7-0.85
    density_max_false_rate: float = Field(default=0.01, ge=0, le=1)
    density_threshold: Optional[float] = None         # None -> taken from the coordination calibration file
    persistence_window: int = Field(default=3, ge=1)  # [GUIDE] W = 3
    pi_candidates: list[float] = [2 / 3, 1.0]
    pi_max_false_coordination: float = Field(default=0.01, ge=0, le=1)   # on non-true candidate group-rounds
    pi_synthetic_rounds: int = Field(default=12, ge=4)
    pi_synthetic_dim: int = Field(default=200, ge=10)
    persistence_pi: Optional[float] = None            # None -> taken from the coordination calibration file
    sync_quantile: float = Field(default=0.05, gt=0, lt=1)
    sync_subsets: int = Field(default=200, ge=10)
    gate_z: float = Field(default=3.0)
    gate_mad_scale: float = Field(default=1.4826, gt=0)
    gate_epsilon: float = Field(default=1e-8, gt=0)
    max_group_share: float = Field(default=0.5, gt=0, le=1)
    calibration_file: Optional[str] = None
    validation_seeds: list[int] = Field(default_factory=lambda: list(range(30, 40)))
    validation_scenarios: list[str] = ["A_single", "B_independent", "C_coordinated", "D_on_off", "E_stealthy"]

    @model_validator(mode="after")
    def _ranges(self) -> "CoordinationCfg":
        if not all(0.7 <= d <= 0.85 for d in self.density_candidates):
            raise ValueError("density_candidates must lie in the guide's range 0.70-0.85")
        if self.density_threshold is not None and not 0.7 <= self.density_threshold <= 0.85:
            raise ValueError("density_threshold must lie in 0.70-0.85")
        if not all(0 < p <= 1 for p in self.pi_candidates):
            raise ValueError("pi_candidates must lie in (0, 1]")
        return self


class TrustCfg(_Strict):
    """Server-side trust layer (P2). Observes updates; aggregation stays FedAvg in P2."""
    methods: list[Literal["M2", "M3", "M4", "M5"]] = ["M2", "M3", "M4", "M5"]
    mad_scale: float = Field(default=1.4826, gt=0)    # consistency constant of the approved robust z
    epsilon: float = Field(default=1e-8, gt=0)        # approved "+ epsilon" in the z denominator
    alpha: float = Field(default=0.7, gt=0, lt=1)     # [GUIDE] memory factor
    memory_init: Literal["first_observation"] = "first_observation"
    variance_window: Literal["all"] | int = "all"     # main: all completed rounds; int = sensitivity only
    r_min: int = Field(default=3, ge=1)               # variance rule applies from this many completed rounds
    calibration_file: Optional[str] = None            # thresholds from honest-only calibration
    reference: Literal["median", "server"] = "median"  # [REC] main: median; server = majority mode (spec Area 5 B)
    server_records: int = Field(default=50, ge=2)     # trusted validation records held by the server (server mode)

    @field_validator("variance_window")
    @classmethod
    def _win(cls, v):
        if isinstance(v, int) and v < 2:
            raise ValueError("variance_window must be 'all' or an integer >= 2")
        return v


class CalibrationCfg(_Strict):
    seeds: list[int] = Field(default_factory=lambda: list(range(200, 220)))
    rounds: Optional[int] = None                      # None = fl.rounds
    warmup_rounds: int = Field(default=3, ge=1)
    quantiles: dict[str, float] = Field(default_factory=lambda: {
        "T_min": 0.01, "T_susp": 0.05, "tau_var": 0.99, "tau_var_susp": 0.95})
    candidate_quantiles: list[float] = Field(default_factory=lambda: [
        0.005, 0.01, 0.025, 0.05, 0.10, 0.90, 0.95, 0.975, 0.99, 0.995])

    @field_validator("quantiles")
    @classmethod
    def _q(cls, v):
        need = {"T_min", "T_susp", "tau_var", "tau_var_susp"}
        if set(v) != need or not all(0 < x < 1 for x in v.values()):
            raise ValueError(f"calibration.quantiles needs exactly {sorted(need)} in (0, 1)")
        return v


class GNNCfg(_Strict):
    """P4 client-level GCN (approved spec Area 6). Values [REC]."""
    hidden: int = 32
    dropout: float = 0.3
    lr: float = 0.01
    weight_decay: float = 5e-4
    max_epochs: int = 300
    patience: int = 20
    batch_graphs: int = 32
    p_thr_max_fpr: float = 0.05
    p_susp: float = 0.3
    train_seeds: list[int] = Field(default_factory=lambda: list(range(0, 30)))
    val_seeds: list[int] = Field(default_factory=lambda: list(range(30, 40)))
    test_seeds: list[int] = Field(default_factory=lambda: list(range(100, 105)))
    shifted_test_seeds: list[int] = Field(default_factory=lambda: list(range(105, 110)))
    scenarios_fixed: list[str] = ["A_single", "C_coordinated", "C_sub"]
    scenarios_swept: list[str] = ["B_independent", "D_on_off", "E_stealthy"]
    fractions: list[float] = [0.1, 0.2, 0.3, 0.4]
    partitions: list[Literal["iid", "non_iid"]] = ["iid", "non_iid"]
    workers: int = Field(default=2, ge=1)


class EvaluationCfg(_Strict):
    decision_threshold: float = Field(default=0.5, gt=0, lt=1)   # [REC] record-level positive if p >= 0.5


class SeedOverrides(_Strict):
    partition: Optional[int] = None
    examples: Optional[int] = None
    attack: Optional[int] = None
    init: Optional[int] = None      # model initialisation
    train: Optional[int] = None     # local training (batch order)
    eval: Optional[int] = None      # evaluation (reserved; P1 evaluation draws no random numbers)
    coordination: Optional[int] = None   # random-subset baseline for synchronized trust
    gnn: Optional[int] = None


class SeedsCfg(_Strict):
    run_seed: int
    overrides: SeedOverrides = SeedOverrides()
    roles: dict[str, tuple[int, int]]

    @field_validator("roles")
    @classmethod
    def _disjoint(cls, roles: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
        items = sorted(roles.items(), key=lambda kv: kv[1][0])
        for name, (lo, hi) in items:
            if lo > hi:
                raise ValueError(f"seed role {name}: lo > hi")
        for (n1, (_, hi1)), (n2, (lo2, _)) in zip(items, items[1:]):
            if lo2 <= hi1:
                raise ValueError(f"seed roles {n1} and {n2} overlap")
        return roles


class RunCfg(_Strict):
    role: Literal["calibration", "gnn_train", "validation", "test", "shifted_test", "live"] = "test"
    scenario: Optional[str] = None
    output_dir: str = "results"


METHOD_NAMES = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8",
                "M8-no_memory", "M8-no_variance", "M8-no_coordination", "M8-no_gnn", "M8-no_coord_features")


class MethodCfg(_Strict):
    """P5: which method decides exclusions and aggregation weights (definitions in fdia/decision/methods.py)."""
    name: str = "M1"
    gnn_dir: str = "results/p4/gnn"                   # frozen P4 models (weights, scaler, p_thr)
    aggregation_epsilon: float = Field(default=1e-12, gt=0)   # sum a_k <= epsilon -> keep W(r-1)

    @field_validator("name")
    @classmethod
    def _known(cls, v):
        if v not in METHOD_NAMES:
            raise ValueError(f"unknown method {v}; known: {METHOD_NAMES}")
        return v


class Config(_Strict):
    schema_version: int
    wording: str
    dataset: DatasetCfg
    split: SplitCfg
    scaling: ScalingCfg
    partition: PartitionCfg
    examples: ExamplesCfg
    eval_sets: EvalSetsCfg
    fl: FLCfg
    attack: AttackCfg
    coordination: CoordinationCfg
    evaluation: EvaluationCfg
    trust: TrustCfg = TrustCfg()
    gnn: GNNCfg = GNNCfg()
    calibration: CalibrationCfg = CalibrationCfg()
    method: MethodCfg = MethodCfg()
    seeds: SeedsCfg
    run: RunCfg

    @model_validator(mode="after")
    def _cross_checks(self) -> "Config":
        if self.split.train + self.split.val + self.split.test != self.dataset.expected_unique_rows:
            raise ValueError("split sizes must sum to dataset.expected_unique_rows")
        k = self.fl.num_clients
        if k not in self.partition.allowed_num_clients:
            raise ValueError(f"fl.num_clients={k} is not supported; allowed: {self.partition.allowed_num_clients}")
        lo, hi = self.seeds.roles[self.run.role]
        if not lo <= self.seeds.run_seed <= hi:
            raise ValueError(f"run_seed {self.seeds.run_seed} is outside the '{self.run.role}' range [{lo}, {hi}]")
        if self.run.role == "calibration" and self.attack.type != "none":
            raise ValueError("calibration runs are honest-only: attack.type must be none")
        a = self.attack
        if a.attacker_ids is not None:
            valid = {client_id(i) for i in range(k)}
            bad = set(a.attacker_ids) - valid
            if bad or len(set(a.attacker_ids)) != len(a.attacker_ids):
                raise ValueError(f"attacker_ids invalid or duplicated for K={k}: {sorted(bad)}")
        n = resolve_num_attackers(a, k)
        if a.type != "none" and n == 0:
            raise ValueError("attack.type is set but resolves to 0 attackers")
        if a.type == "none" and n != 0:
            raise ValueError("attack.type=none but attackers were requested")
        if n > k:
            raise ValueError("more attackers than clients")
        if a.type == "coordinated":
            gs = a.coordinated.group_size
            if gs is not None and gs * a.coordinated.num_groups != n:
                raise ValueError(
                    f"coordinated: group_size*num_groups ({gs}*{a.coordinated.num_groups}) must equal attackers ({n})")
            if gs is None and a.coordinated.num_groups != 1:
                raise ValueError("coordinated: group_size=null means one group of all attackers")
        lo_v, hi_v = self.seeds.roles["validation"]
        if any(not lo_v <= sd <= hi_v for sd in self.coordination.validation_seeds):
            raise ValueError("coordination.validation_seeds must lie in the validation seed role range")
        lo_c, hi_c = self.seeds.roles["calibration"]
        if any(not lo_c <= sd <= hi_c for sd in self.calibration.seeds):
            raise ValueError("calibration.seeds must lie in the calibration seed role range")
        if a.end_round is not None and a.end_round > self.fl.rounds:
            raise ValueError("attack.end_round exceeds fl.rounds")
        return self


def client_id(i: int) -> str:
    return f"c{i:02d}"


def resolve_num_attackers(a: AttackCfg, k: int) -> int:
    """Attacker count: explicit ids > num_attackers > fraction (half-up rounding, min 1 if fraction > 0)."""
    if a.attacker_ids is not None:
        return len(a.attacker_ids)
    if a.num_attackers is not None:
        return a.num_attackers
    if a.attacker_fraction <= 0:
        return 0
    return max(1, int(a.attacker_fraction * k + 0.5))


# ---------------------------------------------------------------- loading

def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def load_config(path: str | Path, overlays: list[str | Path] | None = None,
                overrides: dict[str, Any] | None = None) -> Config:
    """Load YAML, apply overlay files in order, then dotted-key overrides; validate."""
    raw = yaml.safe_load(Path(path).read_text())
    for ov in overlays or []:
        raw = deep_merge(raw, yaml.safe_load(Path(ov).read_text()) or {})
    for dotted, value in (overrides or {}).items():
        _set_dotted(raw, dotted, value)
    return Config.model_validate(raw)


def config_hash(cfg: Config) -> str:
    """Hash of every setting that can affect results; the output location is excluded."""
    data = cfg.model_dump(mode="json")
    data["run"].pop("output_dir", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def dump_config(cfg: Config) -> str:
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
