"""
Configuration for the interference-aware causal digital twin mesh.

Every value here mirrors Table III (testbed) and Table IV (implementation
settings) of the manuscript. The same settings are used by every model-based
controller; nothing is tuned per method.
"""
from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass
class TestbedConfig:
    # substrate
    topology: str = "cost266"
    n_domains: int = 6
    prop_speed_km_per_ms: float = 200.0
    link_capacity_factor: float = 1.35      # x baseline routed load
    access_capacity_factor: float = 1.25    # x domain demand at reference SE
    reference_se: float = 3.5               # bit/s/Hz
    edge_compute_factor: float = 0.66       # x domain demand
    cloud_compute_factor: float = 0.33      # x total demand
    cloud_wan_penalty_ms: float = 6.0
    # time
    epoch_s: float = 10.0
    episode_epochs: int = 180
    # cascade regime
    cascade_epoch: int = 40
    cascade_max_failures: int = 3
    # objectives
    tau_lat_ms: float = 20.0
    tau_adm: float = 0.90
    # reward weights c1..c6 of Eq. (2)
    reward_weights: Tuple[float, ...] = (1.6, 1.5, 0.9, 1.4, 0.5, 0.8)
    # temporal trace split (Section V-B)
    n_fit_traces: int = 49
    n_eval_traces: int = 33
    mobility_pool: int = 15


@dataclass
class TwinConfig:
    ensemble_size: int = 5           # M
    hidden_width: int = 160
    hidden_layers: int = 2
    lr: float = 1.5e-3               # AdamW
    weight_decay: float = 1e-5
    epochs: int = 24
    batch_size: int = 512
    next_state_weight: float = 0.3   # zeta in Eq. (12)


@dataclass
class CertConfig:
    epsilon: float = 0.10            # miscoverage
    n_strata: int = 4                # K
    bandwidth: float = 0.08          # h in Eq. (15)
    grid_points: int = 64            # exposure-index grid for the lookup table
    standardised: bool = True        # Eq. (13); False gives the unstandardised score


@dataclass
class PlannerConfig:
    candidates: int = 48             # N
    rounds: int = 2                  # I
    horizon: int = 2                 # H
    gamma: float = 0.9
    pessimism: float = 1.0           # beta in Eq. (19)
    trust_radius: float = 0.25       # rho in Eq. (31)
    rate_limit: float = 0.3          # eta in Eq. (32)
    risk_penalty: float = 8.0        # lambda_Xi in Eq. (31)
    fd_step: float = 0.05            # epsilon in Eq. (20)


@dataclass
class SyncConfig:
    relevance: float = 0.02          # kappa in Eq. (23)
    refresh_period: int = 5          # T_g
    sig_bytes: int = 32              # b_sig
    psi_bytes: int = 12              # three float32 action-summary values
    sens_bytes: int = 32             # 3 exposure + 3 latency sensitivities + margin + pad
    trim_fraction: float = 0.25      # beta_tr
    audit_tolerance: float = 0.25    # varrho in Eq. (27)
    trust_rate: float = 0.25         # eta_pi
    trust_floor: float = 0.5         # declaration replaced by measurement below this


@dataclass
class ExperimentConfig:
    seeds: Tuple[int, ...] = tuple(range(10))
    regimes: Tuple[str, ...] = ("slicing", "migration", "cascade", "mobility", "adversarial")
    log_episodes: int = 400
    onpolicy_episodes: int = 18
    split: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    n_adversarial: int = 2
    pg_iterations: int = 150
    pg_episodes_per_iter: int = 8
    bootstrap_resamples: int = 20000
    transfer_topologies: Tuple[str, ...] = ("germany50", "india35", "janos-us", "nobel-eu", "norway")


@dataclass
class Config:
    testbed: TestbedConfig = field(default_factory=TestbedConfig)
    twin: TwinConfig = field(default_factory=TwinConfig)
    cert: CertConfig = field(default_factory=CertConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    exp: ExperimentConfig = field(default_factory=ExperimentConfig)

    def as_dict(self):
        return asdict(self)


def quick_config() -> Config:
    """Reduced settings for a fast smoke run (minutes on a laptop CPU).
    Numbers obtained with this profile are NOT comparable to the paper."""
    c = Config()
    c.testbed.episode_epochs = 40
    c.testbed.cascade_epoch = 10
    c.twin.epochs = 10
    c.twin.batch_size = 128
    c.twin.ensemble_size = 3
    c.twin.hidden_width = 64
    c.planner.candidates = 16
    c.exp.seeds = (0, 1)
    c.exp.log_episodes = 24
    c.exp.onpolicy_episodes = 2
    c.exp.pg_iterations = 6
    c.exp.pg_episodes_per_iter = 2
    c.exp.bootstrap_resamples = 2000
    c.exp.transfer_topologies = ("synthetic-a", "synthetic-b")
    return c
