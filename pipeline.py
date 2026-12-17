"""
Building blocks for the experiments: world construction, logging, twin fitting
and calibration (Algorithm 1), closed-loop episodes and evaluation helpers.
"""
import copy
from dataclasses import dataclass

import numpy as np

from conformal import ExposureConditionalCertifier
from config import Config
from simulator import MeshSimulator, exposure
from sndlib_loader import describe, load_topology
from substrate import Substrate
from traces_5g import get_traces, normalise, summary, temporal_split
from twin import TwinEnsemble, fidelity

ADV_RES_SHIFT, ADV_PERM_SHIFT = 0.35, -0.45


@dataclass
class World:
    sub: Substrate
    fit_traces: list
    eval_traces: list
    synthetic_topology: bool
    synthetic_traces: bool
    info: dict


def build_world(cfg: Config, data_dir="data", topology=None, seed=0):
    name = topology or cfg.testbed.topology
    G, dem, syn_t = load_topology(name, data_dir, seed)
    sub = Substrate(G, dem, n_domains=cfg.testbed.n_domains, seed=seed)
    traces, syn_tr = get_traces(f"{data_dir}/5g", cfg.testbed.epoch_s, seed)
    fit_tr, eval_tr = temporal_split(traces, cfg.testbed.n_fit_traces)
    normalise(traces, fit_tr)
    info = {"topology": name, **describe(G, dem), "domain_sizes": sub.domain_sizes.tolist(),
            "traces": summary(traces), "fit_traces": len(fit_tr), "eval_traces": len(eval_tr)}
    return World(sub, fit_tr, eval_tr, syn_t, syn_tr, info)


def make_sim(world, cfg, regime, seed, split="fit", adversaries=()):
    traces = world.fit_traces if split == "fit" else world.eval_traces
    return MeshSimulator(world.sub, traces, cfg.testbed, regime=regime, seed=seed, adversaries=adversaries)


def adversary_set(D, n_adv, seed):
    rng = np.random.default_rng(10_000 + seed)
    return tuple(sorted(rng.choice(D, size=min(n_adv, D), replace=False).tolist())) if n_adv else ()


def corrupt_execution(actions, adversaries):
    """Compromised twins execute more reservation and less transit permeability than
    they declare."""
    a = actions.copy()
    for j in adversaries:
        a[j, 0] = np.clip(a[j, 0] + ADV_RES_SHIFT, 0, 1)
        a[j, 3] = np.clip(a[j, 3] + ADV_PERM_SHIFT, 0, 1)
    return a


# ---------------------------------------------------------------------- episodes
def run_episode(controller, sim, record=False, cert_records=False):
    """Run one episode; returns metrics and, optionally, logged transitions and
    closed-loop certification records."""
    controller.reset()
    D = sim.sub.D
    rows, cert = [], []
    R_all, Y_all, bytes_, msgs, ms = [], [], [], [], []
    s = sim.state()
    while not sim.done():
        planned, declared, nb, nm = controller.act(s)
        executed = corrupt_execution(planned, sim.adversaries)
        y, R, info = sim.step(executed)
        s1 = sim.state()
        if record:
            e = info["exposure"]
            for r in range(D):
                rows.append((r, s[r], executed[r], e[r], y[r], R[r], s1[r]))
        if cert_records and hasattr(controller, "twins"):
            e_hat = controller._last_e_hat
            for r in range(D):
                p = controller.twins[r].predict(s[r], executed[r], e_hat[r])
                cert.append((r, e_hat[r].copy(), p["mu_y"][0, 0], p["sd_y"][0, 0],
                             p["mu_y"][0, 1], p["sd_y"][0, 1], y[r, 0]))
        controller.observe(s, executed, info)
        R_all.append(R)
        Y_all.append(y)
        bytes_.append(nb)
        msgs.append(nm)
        ms.append(controller.decision_ms)
        s = s1
    R_all, Y_all = np.array(R_all), np.array(Y_all)
    lat = np.exp(Y_all[..., 0])
    m = {"reward": float(R_all.mean()), "violation": float(Y_all[..., 4].mean()),
         "latency_ms": float(lat.mean()), "latency_p95_ms": float(np.percentile(lat, 95)),
         "admitted": float(Y_all[..., 1].mean()), "served": float(Y_all[..., 2].mean()),
         "energy": float(Y_all[..., 3].mean()), "bytes_per_epoch": float(np.mean(bytes_)),
         "msgs_per_epoch": float(np.mean(msgs)), "ms_per_epoch": float(np.mean(ms))}
    return m, rows, cert


# ---------------------------------------------------------------------- logging
class Log:
    def __init__(self, D):
        self.D = D
        self.data = {r: {k: [] for k in ("S", "A", "E", "Y", "R", "S1", "ep")} for r in range(D)}

    def add(self, rows, episode):
        for r, s, a, e, y, R, s1 in rows:
            d = self.data[r]
            d["S"].append(s); d["A"].append(a); d["E"].append(e)
            d["Y"].append(y); d["R"].append(R); d["S1"].append(s1); d["ep"].append(episode)

    def arrays(self, r, episodes=None):
        d = self.data[r]
        ep = np.array(d["ep"])
        m = np.ones(len(ep), bool) if episodes is None else np.isin(ep, list(episodes))
        return {k: np.array(v)[m] for k, v in d.items()}

    def episodes(self):
        return sorted(set(self.data[0]["ep"]))

    def n(self):
        return sum(len(self.data[r]["R"]) for r in range(self.D))


def collect_logs(world, cfg, policy_factory, episodes, log=None, start_ep=0, seed=0,
                 regimes=("slicing", "migration", "cascade", "mobility"), verbose=False):
    log = log or Log(world.sub.D)
    rng = np.random.default_rng(seed)
    for k in range(episodes):
        regime = regimes[k % len(regimes)]
        sim = make_sim(world, cfg, regime, seed=int(rng.integers(1 << 30)), split="fit")
        pol = policy_factory(k)
        _, rows, _ = run_episode(pol, sim, record=True)
        log.add(rows, start_ep + k)
        if verbose and (k + 1) % max(1, episodes // 10) == 0:
            print(f"    logged episode {k + 1}/{episodes}")
    return log


def split_episodes(log, fractions, seed=0):
    eps = np.array(log.episodes())
    rng = np.random.default_rng(seed)
    rng.shuffle(eps)
    n1 = int(round(fractions[0] * len(eps)))
    n2 = int(round((fractions[0] + fractions[1]) * len(eps)))
    return set(eps[:n1].tolist()), set(eps[n1:n2].tolist()), set(eps[n2:].tolist())


def fit_twins(log, fit_eps, cfg, use_exposure=True, seed=0, verbose=False):
    twins = []
    for r in range(log.D):
        d = log.arrays(r, fit_eps)
        tw = TwinEnsemble(d["S"].shape[1], use_exposure, cfg.twin, seed=seed * 100 + r)
        if verbose:
            print(f"  fitting twin of domain {r} ({'with' if use_exposure else 'without'} exposure, "
                  f"{len(d['R'])} tuples)")
        tw.fit(d["S"], d["A"], d["E"], d["Y"], d["R"], d["S1"])
        twins.append(tw)
    return twins


def calibrate(twins, log, cal_eps, cfg, standardised=True, conditional=True):
    certs = []
    for r, tw in enumerate(twins):
        d = log.arrays(r, cal_eps)
        c = copy.deepcopy(cfg.cert)
        c.standardised = standardised
        certs.append(ExposureConditionalCertifier(c, conditional=conditional).fit(
            tw, d["S"], d["A"], d["E"], d["Y"]))
    return certs


def twin_fidelity(twins, certs, log, eps):
    out = []
    for r, tw in enumerate(twins):
        d = log.arrays(r, eps)
        f = fidelity(tw, d["S"], d["A"], d["E"], d["Y"], d["R"])
        p = tw.predict(d["S"], d["A"], d["E"])
        for cond, key in ((True, "coverage_stratified"), (False, "coverage_marginal")):
            certs[r].conditional = cond and tw.use_exposure
            up, _, _ = certs[r].bounds(p, d["E"])
            f[key] = float(np.mean(d["Y"][:, 0] <= up))
        certs[r].conditional = True
        out.append(f)
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


# ---------------------------------------------------------------------- certification
def closed_loop_coverage(cert_rows, certs_std, certs_unstd):
    """Coverage and half-width by exposure stratum for marginal vs conditional
    calibration, standardised and unstandardised scores (Table X)."""
    out = []
    for label, certs in (("standardised", certs_std), ("unstandardised", certs_unstd)):
        recs = {k: [] for k in range(certs[0].cfg.n_strata)}
        for r, e, mu, sd, _, _, ytrue in cert_rows:
            c = certs[r]
            k = int(c.stratum(e)[0])
            c.conditional = True
            qc = float(c.quantile(e)[0])
            qm = c.marginal_q
            scale = sd if c.cfg.standardised else 1.0
            recs[k].append((ytrue <= mu + qm * scale, ytrue <= mu + qc * scale, qm * scale, qc * scale))
        allr = []
        for k, v in recs.items():
            if not v:
                continue
            v = np.array(v, float)
            allr.append(v)
            out.append({"score": label, "stratum": f"S{k + 1}", "decisions": len(v),
                        "marginal_coverage": v[:, 0].mean(), "conditional_coverage": v[:, 1].mean(),
                        "marginal_width": v[:, 2].mean(), "conditional_width": v[:, 3].mean()})
        v = np.vstack(allr)
        out.append({"score": label, "stratum": "all", "decisions": len(v),
                    "marginal_coverage": v[:, 0].mean(), "conditional_coverage": v[:, 1].mean(),
                    "marginal_width": v[:, 2].mean(), "conditional_width": v[:, 3].mean()})
    return out


# ---------------------------------------------------------------------- interference check
def interference_residual(world, cfg, n_pairs=400, seed=0, near=0.03):
    """Empirical counterpart of Eq. (7): at a fixed local state and local action,
    compare outcomes of pairs of foreign profiles. Returns the median log-latency gap
    for exposure-matched pairs (delta_r), for the top decile of exposure separation,
    and the least-squares slope of gap on exposure distance (L_r)."""
    rng = np.random.default_rng(seed)
    D = world.sub.D
    gaps, dists, raw = [], [], []
    for i in range(n_pairs):
        sim = make_sim(world, cfg, "slicing", seed=int(rng.integers(1 << 30)), split="fit")
        for _ in range(int(rng.integers(1, 20))):
            sim.step(np.clip(rng.uniform(0, 1, (D, 4)), 0, 1))
        r = int(rng.integers(D))
        a1 = rng.uniform(0, 1, (D, 4))
        a2 = rng.uniform(0, 1, (D, 4))
        if i % 2 == 0:
            # exposure-matched pair: move two foreign domains in opposite directions on each
            # exposure coordinate, scaled by their weights, so the weighted sum is unchanged
            # while the raw foreign profile (and which links are affected) differs
            a2 = a1.copy()
            others = [j for j in range(D) if j != r]
            wts = {0: world.sub.omega[r], 2: world.sub.nu, 3: world.sub.omega[r]}
            for col, wv in wts.items():
                j, k = rng.choice(others, 2, replace=False)
                if wv[j] < 1e-3 or wv[k] < 1e-3:
                    continue
                step = rng.uniform(-0.4, 0.4)
                lim = min(1.0, (1 - a1[j, col]) * wv[j] if step > 0 else a1[j, col] * wv[j],
                          a1[k, col] * wv[k] if step > 0 else (1 - a1[k, col]) * wv[k])
                dv = np.sign(step) * min(abs(step) * min(wv[j], wv[k]), lim)
                a2[j, col] += dv / wv[j]
                a2[k, col] -= dv / wv[k]
            a2 = np.clip(a2, 0, 1)
        a2[r] = a1[r]
        e1 = exposure(a1, world.sub.omega, world.sub.nu)[r]
        e2 = exposure(a2, world.sub.omega, world.sub.nu)[r]
        s1, s2 = copy.deepcopy(sim), copy.deepcopy(sim)
        s1.rng = np.random.default_rng(1)
        s2.rng = np.random.default_rng(1)
        y1, _, _ = s1.step(a1)
        y2, _, _ = s2.step(a2)
        world.sub.reset_failures()
        gaps.append(abs(y1[r, 0] - y2[r, 0]))
        dists.append(np.abs(e1 - e2).sum())
        raw.append(np.abs(np.delete(a1, r, 0) - np.delete(a2, r, 0)).sum())
    gaps, dists, raw = map(np.array, (gaps, dists, raw))
    matched = dists < near
    top = dists >= np.quantile(dists, 0.9)
    slope = float(np.polyfit(dists, gaps, 1)[0])
    return {"pairs": int(n_pairs), "matched_pairs": int(matched.sum()),
            "delta_median_gap": float(np.median(gaps[matched])) if matched.any() else float("nan"),
            "matched_raw_profile_diff_median": float(np.median(raw[matched])) if matched.any() else float("nan"),
            "top_decile_median_gap": float(np.median(gaps[top])), "slope_L": slope}
