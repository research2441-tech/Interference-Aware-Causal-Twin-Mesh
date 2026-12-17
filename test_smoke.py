"""
Unit and smoke tests.  Run:  python test_smoke.py   (or: pytest -q test_smoke.py)
"""
import copy
import warnings

import numpy as np

warnings.filterwarnings("ignore")

import pipeline as P
from aggregation import aggregate_exposure, trimmed_weighted_mean
from agent import TwinMeshController
from baselines import BehaviourPolicy
from conformal import weighted_quantile
from config import SyncConfig, quick_config
from simulator import exposure, psi


def test_coupling_rows_sum_to_one():
    cfg = quick_config()
    w = P.build_world(cfg, "data")
    assert np.allclose(w.sub.omega.sum(1), 1.0)
    assert np.isclose(w.sub.nu.sum(), 1.0)


def test_exposure_ignores_own_action():
    cfg = quick_config()
    w = P.build_world(cfg, "data")
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, (w.sub.D, 4))
    b = a.copy()
    b[2] = rng.uniform(0, 1, 4)
    assert np.allclose(exposure(a, w.sub.omega, w.sub.nu)[2], exposure(b, w.sub.omega, w.sub.nu)[2])


def test_trimmed_mean_caps_outlier():
    vals = np.array([0.4, 0.42, 0.41, 0.39, 10.0])
    wts = np.ones(5)
    assert trimmed_weighted_mean(vals, wts, 0.25) < 0.45
    assert trimmed_weighted_mean(vals, wts, 0.0) > 2.0


def test_robust_aggregate_limits_a_lie():
    cfg = quick_config()
    w = P.build_world(cfg, "data")
    D, sy = w.sub.D, SyncConfig()
    rng = np.random.default_rng(1)
    honest = psi(np.clip(rng.normal(0.5, 0.05, (D, 4)), 0, 1))
    lied = honest.copy()
    lied[1] = [1.0, 1.0, 1.0]                     # domain 1 declares an extreme summary
    trust = np.ones(D)
    r = int(np.argmax(w.sub.omega[:, 1] * (np.arange(D) != 1)))   # most exposed neighbour
    plain = np.abs(aggregate_exposure(r, lied, w.sub.omega, w.sub.nu, trust, sy, robust=False)
                   - aggregate_exposure(r, honest, w.sub.omega, w.sub.nu, trust, sy, robust=False))
    robust = np.abs(aggregate_exposure(r, lied, w.sub.omega, w.sub.nu, trust, sy)
                    - aggregate_exposure(r, honest, w.sub.omega, w.sub.nu, trust, sy))
    assert robust.sum() <= plain.sum() + 1e-9


def test_weighted_quantile():
    s = np.arange(10.0)
    w = np.full(10, 1 / 11)          # mass 1/11 reserved for the test point
    assert weighted_quantile(s, w, 0.5) == 5.0
    assert weighted_quantile(s, w, 0.95) == float("inf")


def test_end_to_end_tiny():
    cfg = quick_config()
    cfg.testbed.episode_epochs = 12
    cfg.twin.epochs = 2
    w = P.build_world(cfg, "data")
    D = w.sub.D
    log = P.collect_logs(w, cfg, lambda k: BehaviourPolicy(D, np.random.default_rng(k)), 6, seed=0)
    f, c, h = P.split_episodes(log, (0.5, 0.25, 0.25))
    tw = P.fit_twins(log, f, cfg, True)
    ce = P.calibrate(tw, log, c, cfg)
    ctl = TwinMeshController(tw, copy.deepcopy(ce), w.sub, cfg)
    m, _, cert = P.run_episode(ctl, P.make_sim(w, cfg, "adversarial", 0, "eval", adversaries=(0,)),
                               cert_records=True)
    assert np.isfinite(m["reward"]) and m["bytes_per_epoch"] > 0 and len(cert) == D * 12
    assert ctl.trust.pi[1, 0] < 1.0      # misreporting domain 0 lost trust


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
