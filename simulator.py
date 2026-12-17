"""
Analytic multi-domain cloud-edge simulator (Section V-A).

Topology, demand matrix and access traces are measured; queueing, compute and
failure models are analytic. Only relative comparisons between controllers run
on the same substrate should be read as evidence.

Action of domain r, a_r in [0,1]^4:
  a[0] reservation for the latency-critical slice on links the domain owns
  a[1] share of local edge compute given to the critical slice
  a[2] fraction of critical work offloaded to the shared cloud pool
  a[3] permeability granted to transit traffic originating elsewhere

Outcome y_r = (log latency [log ms], admitted critical fraction,
               served elastic fraction, energy proxy, violation indicator)
"""
import numpy as np

from config import TestbedConfig

A_DIM, Y_DIM, E_DIM = 4, 5, 3
NOMINAL_ACTION = np.array([0.45, 0.55, 0.30, 0.85])
SAFE_ACTION = np.array([0.60, 0.70, 0.20, 0.70])


def psi(a):
    """Action summary psi(a) = (reservation, offload, transit restriction)."""
    a = np.asarray(a)
    return np.stack([a[..., 0], a[..., 2], 1.0 - a[..., 3]], axis=-1)


def exposure(actions, omega, nu):
    """Eq. (5): e_r = sum_{j != r} w_{r,j} psi(a_j); coordinate 2 is weighted by the
    demand share nu_j (cloud contention), coordinates 1 and 3 by omega_{r,j}."""
    D = actions.shape[0]
    ps = psi(actions)                              # D x 3
    off = 1.0 - np.eye(D)
    W = omega * off                                # r x j
    e = np.zeros((D, E_DIM))
    e[:, 0] = W @ ps[:, 0]
    e[:, 1] = (off * nu[None, :]) @ ps[:, 1]
    e[:, 2] = W @ ps[:, 2]
    return e


def reward(y, a, a_prev, cfg: TestbedConfig):
    """Eq. (2), with y[0] = log latency in ms."""
    c1, c2, c3, c4, c5, c6 = cfg.reward_weights
    lat = np.exp(y[..., 0])
    return (c1 * np.minimum(1, y[..., 1]) + c2 * np.minimum(1, y[..., 2]) - c3 * y[..., 3]
            - c4 * y[..., 4] - c5 * np.maximum(0.0, lat / cfg.tau_lat_ms - 1.0)
            - c6 * np.abs(a[..., 1] - a_prev[..., 1]))


def _qdelay(u, scale):
    u = np.maximum(u, 0.0)
    lin = 0.92
    core = scale * np.minimum(u, lin) / (1.0 - np.minimum(u, lin))
    slope = scale / (1.0 - lin) ** 2
    return core + slope * np.maximum(0.0, u - lin)


class MeshSimulator:
    STATE_DIM = 14

    def __init__(self, substrate, traces, cfg: TestbedConfig, regime="slicing",
                 seed=0, adversaries=()):
        self.sub = substrate
        self.cfg = cfg
        self.regime = regime
        self.rng = np.random.default_rng(seed)
        self.adversaries = set(adversaries)
        D = substrate.D
        base_load = substrate.baseline_link_load()
        floor = 0.05 * max(base_load.mean(), 1e-9)
        self.C = cfg.link_capacity_factor * np.maximum(base_load, floor)
        self.access_cap = cfg.access_capacity_factor * substrate.dom_demand
        self.edge_cap = cfg.edge_compute_factor * substrate.dom_demand
        self.cloud_cap = cfg.cloud_compute_factor * substrate.dom_demand.sum()
        # trace assignment and offsets fixed by the seed
        pool = traces
        if regime == "mobility":
            veh = [t for t in traces if t.vehicular and t.download] or [t for t in traces if t.vehicular] or traces
            pool = veh
        self.trace_of = [pool[i] for i in self.rng.integers(0, len(pool), D)]
        self.offset = [int(self.rng.integers(0, max(1, t.n_epochs))) for t in self.trace_of]
        self.t = 0
        self.failures = 0
        substrate.reset_failures()
        self.a_prev = np.tile(NOMINAL_ACTION, (D, 1))
        self.last_y = np.zeros((D, Y_DIM))
        self.last_y[:, 0] = np.log(cfg.tau_lat_ms * 0.8)
        self.last_y[:, 1:3] = 0.95
        self.last_util = np.zeros(len(self.C))
        self.last_edge_u = np.zeros(D)
        self.last_cloud_u = 0.0
        self._exo = self._exogenous(0)

    # ------------------------------------------------------------------ exogenous
    def _exogenous(self, t):
        D = self.sub.D
        m, se, ho = np.zeros(D), np.zeros(D), np.zeros(D)
        for r, tr in enumerate(self.trace_of):
            k = (self.offset[r] + t) % tr.n_epochs
            m[r] = tr.demand_mult[k]
            se[r] = tr.se[k]
            ho[r] = tr.handovers[k]
        if self.regime == "migration":
            ph = 2 * np.pi * (t / 60.0 + np.arange(D) / D)
            m = m * (1.0 + 0.45 * np.cos(ph))
        if self.regime == "mobility":
            m = m * (1.0 + 0.6 * ho)
        crit_share = np.clip(0.30 + 0.05 * np.tanh(ho) + 0.04 * (3.5 - se) / 3.5, 0.2, 0.45)
        return {"mult": m, "se": se, "ho": ho, "crit_share": crit_share}

    def state(self):
        """Local state s_r(t) = Psi_r(telemetry): exogenous measurements, owned-link
        utilisation, last outcome and last action."""
        D = self.sub.D
        ex = self._exo
        s = np.zeros((D, self.STATE_DIM))
        for r in range(D):
            own = self.sub.owned_links(r)
            u = self.last_util[own] if own.size else np.zeros(1)
            s[r] = [ex["mult"][r], ex["crit_share"][r], ex["se"][r] / 5.5547, ex["ho"][r],
                    u.mean(), u.max(), self.last_y[r, 0] / np.log(100.0), self.last_y[r, 1],
                    self.last_edge_u[r], self.last_cloud_u, *self.a_prev[r]]
        return s

    # ------------------------------------------------------------------ dynamics
    def step(self, actions):
        """Apply executed actions (D x 4); returns y (D x 5), reward (D,), info."""
        cfg, sub = self.cfg, self.sub
        a = np.clip(np.asarray(actions, dtype=float), 0.0, 1.0)
        D = sub.D
        ex = self._exo
        mult = ex["mult"][sub.src_dom]
        d_pair = sub.base_demand * mult * sub.reachable
        # critical slice on regional pairs, scaled to the domain critical share
        crit_raw = d_pair * sub.crit_mask
        dom_tot = np.bincount(sub.src_dom, weights=d_pair, minlength=D)
        dom_crit_raw = np.bincount(sub.src_dom, weights=crit_raw, minlength=D) + 1e-12
        scale = np.minimum(1.0, ex["crit_share"] * dom_tot / dom_crit_raw)
        crit = crit_raw * scale[sub.src_dom]
        elas = d_pair - crit

        own_a = a[sub.owner]                         # per-link owner action
        res, perm = own_a[:, 0], own_a[:, 3]
        cap_c = self.C * (0.25 + 0.75 * res)
        cap_e = self.C * (1.0 - 0.75 * res)

        # transit restriction: elastic traffic throttled by the least permeable foreign owner
        perm_mat = np.where(sub.foreign, perm[None, :], 1.0)
        transit = perm_mat.min(1)
        el_off = elas * transit
        Lc = crit @ sub.P
        Le = el_off @ sub.P
        uc, ue = Lc / cap_c, Le / cap_e
        tot_u = (Lc + Le) / self.C
        overload = 8.0 * np.maximum(0.0, tot_u - 1.0)       # soft isolation penalty (ms)
        q_c = _qdelay(uc, 0.35) + overload
        BIG = 1e9
        adm_net = np.where(sub.P, 1.0 / np.maximum(uc, 1e-9)[None, :], BIG).min(1)
        adm_net = np.minimum(1.0, np.where(adm_net >= BIG, 1.0, adm_net))
        srv_net = np.where(sub.P, 1.0 / np.maximum(ue, 1e-9)[None, :], BIG).min(1)
        srv_net = np.minimum(1.0, np.where(srv_net >= BIG, 1.0, srv_net)) * transit
        lat_pair = sub.prop_ms + (sub.P * q_c[None, :]).sum(1)

        # access
        acc_cap = self.access_cap * ex["se"] / cfg.reference_se
        u_acc = dom_tot / np.maximum(acc_cap, 1e-9)
        lat_acc = _qdelay(u_acc, 0.6)
        adm_acc = np.minimum(1.0, 1.0 / np.maximum(u_acc, 1e-9))

        # compute: edge share for the critical slice, offload to the shared cloud
        crit_dom = np.bincount(sub.src_dom, weights=crit, minlength=D)
        elas_dom = dom_tot - crit_dom
        comp, off = np.maximum(a[:, 1], 0.03), a[:, 2]
        edge_load = crit_dom * (1 - off)
        edge_capc = self.edge_cap * comp
        u_edge = edge_load / np.maximum(edge_capc, 1e-9)
        cloud_load = (crit_dom * off).sum()
        u_cloud = cloud_load / self.cloud_cap
        lat_edge = 2.0 + _qdelay(u_edge, 1.2)
        lat_cloud = cfg.cloud_wan_penalty_ms + 2.0 + _qdelay(u_cloud, 1.2)
        mig = 0.0
        if self.regime == "migration":
            mig = 25.0 * np.abs(a[:, 1] - self.a_prev[:, 1])  # service migration stall
        lat_comp = (1 - off) * lat_edge + off * lat_cloud + mig
        adm_comp = np.minimum(1.0, (edge_capc + off * crit_dom / max(1.0, u_cloud))
                              / np.maximum(crit_dom, 1e-9))
        el_comp = np.minimum(1.0, self.edge_cap * (1 - comp) / np.maximum(0.45 * elas_dom, 1e-9))

        y = np.zeros((D, Y_DIM))
        for r in range(D):
            mc = (sub.src_dom == r) & (crit > 0)
            me = (sub.src_dom == r) & (elas > 0)
            wc = crit[mc]
            lat_net = np.sum(wc * lat_pair[mc]) / max(wc.sum(), 1e-9)
            adm_n = np.sum(wc * adm_net[mc]) / max(wc.sum(), 1e-9)
            we = elas[me]
            srv_n = np.sum(we * srv_net[me]) / max(we.sum(), 1e-9)
            lat = (lat_net + lat_acc[r] + lat_comp[r]) * np.exp(self.rng.normal(0, 0.08))
            adm = adm_n * adm_acc[r] * adm_comp[r]
            srv = srv_n * adm_acc[r] * el_comp[r]
            own = sub.owned_links(r)
            energy = (0.45 * min(1.5, (edge_load[r] + 0.45 * elas_dom[r]) / max(self.edge_cap[r], 1e-9))
                      + 0.35 * off[r] * crit_dom[r] / max(sub.dom_demand[r], 1e-9) * 2.0
                      + 0.20 * (res[own].mean() if own.size else 0.0))
            viol = float(lat > cfg.tau_lat_ms or adm < cfg.tau_adm)
            y[r] = [np.log(max(lat, 0.1)), adm, srv, energy, viol]
        R = reward(y, a, self.a_prev, cfg)

        info = {"util": tot_u, "u_cloud": u_cloud, "exposure": exposure(a, sub.omega, sub.nu),
                "latency_ms": np.exp(y[:, 0]), "failed": len(sub.failed)}
        # bookkeeping and regime events
        self.last_util, self.last_y = tot_u, y
        self.last_edge_u, self.last_cloud_u = np.minimum(u_edge, 3.0), min(u_cloud, 3.0)
        self.a_prev = a.copy()
        self.t += 1
        if self.regime == "cascade":
            self._cascade(tot_u)
        self._exo = self._exogenous(self.t)
        return y, R, info

    def _cascade(self, util):
        cfg = self.cfg
        if self.failures >= cfg.cascade_max_failures:
            return
        alive = np.array([k not in self.sub.failed for k in range(len(util))])
        if self.t == cfg.cascade_epoch:
            k = int(np.argmax(np.where(alive, util, -1)))
            self.sub.fail_link(k)
            self.failures += 1
        elif self.t > cfg.cascade_epoch:
            cand = np.where(alive & (util > 1.05))[0]
            for k in cand:
                if self.failures < cfg.cascade_max_failures and self.rng.random() < 0.15:
                    self.sub.fail_link(int(k))
                    self.failures += 1
                    break

    def done(self):
        return self.t >= self.cfg.episode_epochs
