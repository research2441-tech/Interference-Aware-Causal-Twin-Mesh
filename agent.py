"""
Bounded autonomous twin agents and the two-phase coordination protocol
(Section IV-C to IV-F, Algorithm 2).

`TwinMeshController` implements the proposed framework. Its switches turn
individual elements off for the ablation study and also produce two of the
model-based baselines:

  independent predictive control : use_exposure=False, coordinate=False
  uncoordinated causal twin      : coordinate=False, observe_realised=True,
                                   price=False, joint=False, conditional=False
  unrestricted coordination      : unrestricted=True (two full-exchange rounds,
                                   no relevance gate)
"""
import time

import numpy as np

from aggregation import TrustLedger, aggregate_exposure
from config import Config
from simulator import A_DIM, E_DIM, NOMINAL_ACTION, SAFE_ACTION, exposure, psi


class TwinMeshController:
    name = "proposed"

    def __init__(self, twins, certifiers, substrate, cfg: Config, nominal=None, seed=0,
                 use_exposure=True, coordinate=True, price=True, risk_screen=True, joint=True,
                 robust=True, conditional=True, gate=True, observe_realised=False,
                 unrestricted=False, name=None):
        self.twins, self.certs = twins, certifiers
        self.sub, self.cfg = substrate, cfg
        self.D = substrate.D
        nom = NOMINAL_ACTION if nominal is None else np.asarray(nominal, float)
        self.nominal = np.tile(nom, (self.D, 1)) if nom.ndim == 1 else nom.copy()
        self.safe = np.tile(SAFE_ACTION, (self.D, 1))
        self.rng = np.random.default_rng(seed)
        self.use_exposure, self.coordinate = use_exposure, coordinate
        self.price, self.risk_screen, self.joint = price, risk_screen, joint
        self.robust, self.gate, self.observe_realised = robust, gate, observe_realised
        self.unrestricted = unrestricted
        for c in self.certs:
            c.conditional = conditional and use_exposure
        if name:
            self.name = name
        self.reset()

    # ------------------------------------------------------------------ episode state
    def reset(self):
        D = self.D
        self.declared_a = self.nominal.copy()         # standing declarations (a-bar)
        self.declared_psi = psi(self.declared_a)
        self.executed_prev = self.nominal.copy()
        self.g = np.zeros((D, E_DIM))                 # reward sensitivities (broadcast)
        self.h = np.zeros((D, E_DIM))                 # latency sensitivities (broadcast)
        self.m = np.full(D, 1.0)                      # latency margins (log scale)
        self.trust = TrustLedger(D, self.cfg.sync)
        self.realised_e = exposure(self.nominal, self.sub.omega, self.sub.nu)
        self.t = 0
        self.cert_log = []

    # ------------------------------------------------------------------ helpers
    def _jacobian_delta(self, r, delta):
        """Eq. (21): change of every neighbour's exposure caused by delta = a - a_bar_r.
        Returns D x 3 (row r zero)."""
        om, nu = self.sub.omega, self.sub.nu
        dE = np.zeros((delta.shape[0], self.D, E_DIM))
        dE[:, :, 0] = om[:, r][None, :] * delta[:, None, 0]
        dE[:, :, 1] = nu[r] * delta[:, None, 2]
        dE[:, :, 2] = -om[:, r][None, :] * delta[:, None, 3]
        dE[:, r, :] = 0.0
        return dE

    def _estimate_exposure(self, r):
        if not self.use_exposure:
            return np.zeros(E_DIM)
        if self.observe_realised or not self.coordinate:
            return self.realised_e[r]
        decl = self.trust.effective_declarations(r, self.declared_psi)
        return aggregate_exposure(r, decl, self.sub.omega, self.sub.nu,
                                  self.trust.pi[r], self.cfg.sync, robust=self.robust)

    def _candidates(self, r, centre_extra=None):
        p = self.cfg.planner
        lo = np.clip(self.nominal[r] - p.trust_radius, 0, 1)
        hi = np.clip(self.nominal[r] + p.trust_radius, 0, 1)
        C = self.rng.uniform(lo, hi, size=(p.candidates, A_DIM))
        extra = [self.nominal[r], self.safe[r], np.clip(self.declared_a[r], lo, hi)]
        if centre_extra is not None:
            extra.append(np.clip(centre_extra, lo, hi))
        return np.vstack([C] + extra), lo, hi

    def _score(self, r, s, cand, e_hat):
        """Penalised priced objective J_r(a) - lambda * Xi_r(a) (Eqs. 19, 22, 30, 31)."""
        p, tb = self.cfg.planner, self.cfg.testbed
        tw, ce = self.twins[r], self.certs[r]
        n = len(cand)
        S = np.tile(s, (n, 1))
        E = np.tile(e_hat, (n, 1))
        V = np.zeros(n)
        pred0 = None
        for hstep in range(p.horizon):
            pr = tw.predict(S, cand, E)
            if hstep == 0:
                pred0 = pr
            V += (p.gamma ** hstep) * (pr["mu_r"] - p.pessimism * pr["sd_r"])
            S = pr["s_next"]
        J = V.copy()
        delta = cand - self.declared_a[r]
        dE = self._jacobian_delta(r, delta)            # n x D x 3
        if self.price and self.coordinate:
            J += np.einsum("ndk,dk->n", dE, self.g)    # externality price, Eq. (22)
        xi = np.zeros(n)
        lat_up, adm_lo, q = ce.bounds(pred0, E)
        if self.risk_screen:
            xi += np.maximum(0.0, lat_up - np.log(tb.tau_lat_ms))
            xi += 2.0 * np.maximum(0.0, tb.tau_adm - adm_lo)
        if self.joint and self.coordinate:
            others = [j for j in range(self.D) if j != r]
            viol = np.einsum("ndk,dk->nd", dE, self.h) - self.m[None, :]
            xi += np.maximum(0.0, viol[:, others].max(1))
        return J - p.risk_penalty * xi, pred0, lat_up, q

    def _plan(self, r, s, e_hat):
        """Sampling planner with I refinement rounds inside the trust region (Eq. 31)."""
        p = self.cfg.planner
        cand, lo, hi = self._candidates(r)
        best = None
        for it in range(p.rounds):
            sc, pred0, lat_up, q = self._score(r, s, cand, e_hat)
            o = np.argsort(-sc)
            if best is None or sc[o[0]] > best[1]:
                k = o[0]
                best = (cand[k].copy(), sc[k], pred0["mu_y"][k], pred0["sd_y"][k], lat_up[k], q[k])
            if it + 1 < p.rounds:
                elite = cand[o[: max(4, len(cand) // 6)]]
                mu, sd = elite.mean(0), elite.std(0) + 0.02
                new = np.clip(self.rng.normal(mu, sd, size=(p.candidates, A_DIM)), lo, hi)
                cand = np.vstack([new, self.nominal[r], self.safe[r], best[0]])
        return best

    def _gate(self, r, a):
        """Eq. (23): release only if the change could alter a neighbour's decision."""
        if not self.gate:
            return True
        om = self.sub.omega[:, r].copy()
        om[r] = 0.0
        g_inf = np.abs(self.g).max(1)
        change = np.abs(psi(a) - psi(self.declared_a[r])).max()
        return float((om * g_inf).max() * change) > self.cfg.sync.relevance

    # ------------------------------------------------------------------ one epoch
    def act(self, states):
        """Algorithm 2 for every domain. Returns planned actions (D x 4),
        declared summaries (D x 3) and per-epoch communication statistics."""
        t0 = time.perf_counter()
        D, sy = self.D, self.cfg.sync
        n_bytes, n_msgs = 0.0, 0
        if self.unrestricted:
            plans, n_bytes, n_msgs = self._act_unrestricted(states)
        else:
            # declaration phase
            if self.coordinate:
                for r in range(D):
                    e_hat = self._estimate_exposure(r)
                    a_prov = self._plan(r, states[r], e_hat)[0]
                    fire = self._gate(r, a_prov)
                    refresh = (self.t % sy.refresh_period == 0)
                    n_bytes += (D - 1) * (sy.sig_bytes + sy.psi_bytes * fire + sy.sens_bytes * refresh)
                    n_msgs += (D - 1) * int(fire or refresh)
                    if fire:
                        self.declared_a[r] = a_prov
                        self.declared_psi[r] = psi(a_prov)
            # commitment phase
            plans = np.zeros((D, A_DIM))
            for r in range(D):
                e_hat = self._estimate_exposure(r)
                a_star, _, mu_y, sd_y, lat_up, q = self._plan(r, states[r], e_hat)
                plans[r] = a_star
                self.cert_log.append((r, self.t, e_hat.copy(), lat_up, mu_y[0], sd_y[0], q))
        eta = self.cfg.planner.rate_limit
        actions = eta * self.executed_prev + (1 - eta) * plans        # Eq. (32)
        self._last_e_hat = np.array([self._estimate_exposure(r) for r in range(D)])
        self.decision_ms = 1000 * (time.perf_counter() - t0)
        return actions, self.declared_psi.copy(), n_bytes, n_msgs

    def _act_unrestricted(self, states):
        D, sy = self.D, self.cfg.sync
        plans = self.declared_a.copy()
        n_bytes = 0.0
        for _round in range(2):
            new = np.zeros_like(plans)
            for r in range(D):
                e_hat = exposure(plans, self.sub.omega, self.sub.nu)[r]
                new[r] = self._plan(r, states[r], e_hat)[0]
                own = len(self.sub.owned_links(r))
                n_bytes += (D - 1) * (4 * (states.shape[1] + own + A_DIM) + sy.sig_bytes)
            plans = new
        self.declared_a = plans.copy()
        self.declared_psi = psi(plans)
        for r in range(D):
            e_hat = exposure(plans, self.sub.omega, self.sub.nu)[r]
            _, _, mu_y, sd_y, lat_up, q = self._plan(r, states[r], e_hat)
            self.cert_log.append((r, self.t, e_hat, lat_up, mu_y[0], sd_y[0], q))
        return plans, n_bytes, 2 * D * (D - 1)

    def observe(self, states, executed, info):
        """After actuation: trust audit (Eq. 27), realised exposure and, every T_g
        epochs, refresh of the broadcast sensitivities (Eq. 20) and margins."""
        tb = self.cfg.testbed
        self.trust.update(self.declared_psi, psi(executed))
        self.realised_e = info["exposure"]
        self.executed_prev = executed.copy()
        if self.coordinate and self.use_exposure and self.t % self.cfg.sync.refresh_period == 0:
            for r in range(self.D):
                e = self._last_e_hat[r]
                g, h = self.twins[r].sensitivity(states[r], executed[r], e, self.cfg.planner.fd_step)
                self.g[r], self.h[r] = g, h
                mu = self.twins[r].predict(states[r], executed[r], e)["mu_y"][0, 0]
                self.m[r] = np.log(tb.tau_lat_ms) - mu
        self.t += 1
