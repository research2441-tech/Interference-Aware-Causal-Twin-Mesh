"""
Baseline controllers and the logging (behaviour) policy (Section V-C, V-D).

  StaticController      best fixed action profile from an exhaustive grid search
  ReactiveController    threshold rule on measured load, latency and radio efficiency
  PolicyGradient        parameter-shared actors with a centralised critic; the
                        constrained variant ascends a dual variable on the violation rate
  BehaviourPolicy       positivity-preserving logging policy (45/30/25 mixture)

All controllers expose reset(), act(states) and observe(states, executed, info).
"""
import itertools
import time

import numpy as np
import torch
import torch.nn as nn

from simulator import A_DIM, NOMINAL_ACTION, psi


class _Base:
    name = "base"
    decision_ms = 0.0
    cert_log = ()

    def reset(self):
        pass

    def observe(self, states, executed, info):
        pass

    def _ret(self, actions, t0):
        self.decision_ms = 1000 * (time.perf_counter() - t0)
        return actions, psi(actions), 0.0, 0


class StaticController(_Base):
    name = "static"

    def __init__(self, action, D):
        self.a = np.tile(np.asarray(action, float), (D, 1))

    def act(self, states):
        t0 = time.perf_counter()
        return self._ret(self.a.copy(), t0)


def static_grid_search(make_sim, D, levels=(0.2, 0.4, 0.6, 0.8), episodes=2, epochs=None):
    """Exhaustive search over a common action profile, evaluated on fit-split episodes."""
    best, best_r = None, -np.inf
    for a in itertools.product(levels, repeat=A_DIM):
        a = np.array(a)
        tot = []
        for ep in range(episodes):
            sim = make_sim(ep)
            T = epochs or sim.cfg.episode_epochs
            act = np.tile(a, (D, 1))
            rs = []
            for _ in range(T):
                _, R, _ = sim.step(act)
                rs.append(R.mean())
            tot.append(np.mean(rs))
        m = float(np.mean(tot))
        if m > best_r:
            best, best_r = a, m
    return best, best_r


def reactive_action(states, prev, tau_frac=0.8):
    """Threshold rule representative of deployed closed loops."""
    a = prev.copy()
    for r, s in enumerate(states):
        mult, crit, se, ho, u_mean, u_max, loglat, adm, edge_u, cloud_u = s[:10]
        lat_ms = np.exp(loglat * np.log(100.0))
        hot = lat_ms > tau_frac * 20.0 or u_max > 0.85 or adm < 0.92
        if hot:
            a[r, 0] += 0.08
            a[r, 2] += 0.06 if edge_u > 0.9 and cloud_u < 0.8 else -0.02
            a[r, 1] += 0.06 if edge_u > 0.8 else 0.0
            a[r, 3] -= 0.06 if u_max > 0.95 else 0.0
        else:
            a[r] += 0.1 * (NOMINAL_ACTION - a[r])
        if se < 0.4:
            a[r, 0] += 0.04
    return np.clip(a, 0.0, 1.0)


class ReactiveController(_Base):
    name = "reactive"

    def __init__(self, D):
        self.D = D
        self.reset()

    def reset(self):
        self.prev = np.tile(NOMINAL_ACTION, (self.D, 1))

    def act(self, states):
        t0 = time.perf_counter()
        self.prev = reactive_action(states, self.prev)
        return self._ret(self.prev.copy(), t0)


class BehaviourPolicy(_Base):
    """45 %: constant uniform base per episode; 30 %: state-independent perturbation of
    the nominal point; 25 %: reactive rule. Independent noise throughout."""
    name = "behaviour"

    def __init__(self, D, rng, noise=0.05):
        self.D, self.rng, self.noise = D, rng, noise
        self.reset()

    def reset(self):
        u = self.rng.random()
        self.mode = "uniform" if u < 0.45 else ("perturb" if u < 0.75 else "reactive")
        if self.mode == "uniform":
            self.base = self.rng.uniform(0, 1, (self.D, A_DIM))
        else:
            self.base = np.clip(NOMINAL_ACTION + self.rng.uniform(-0.25, 0.25, (self.D, A_DIM)), 0, 1)
        self.prev = self.base.copy()

    def act(self, states):
        t0 = time.perf_counter()
        if self.mode == "reactive":
            self.prev = reactive_action(states, self.prev)
            a = self.prev
        else:
            a = self.base
        a = np.clip(a + self.rng.normal(0, self.noise, a.shape), 0, 1)
        return self._ret(a, t0)


# ---------------------------------------------------------------------- policy gradient
class _Actor(nn.Module):
    def __init__(self, d_in, width=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                               nn.Linear(width, A_DIM))
        self.log_std = nn.Parameter(torch.full((A_DIM,), -1.2))

    def forward(self, x):
        return torch.sigmoid(self.f(x)), self.log_std.exp()


class PolicyGradient(_Base):
    """Shared actor over (local state, domain one-hot) and a centralised critic over the
    joint state; advantage actor-critic on the mesh-average reward. With
    constrained=True a Lagrange multiplier on the violation rate is ascended."""

    def __init__(self, D, state_dim, constrained=False, epsilon=0.10, seed=0, lr=3e-3):
        torch.manual_seed(seed)
        self.D, self.ds = D, state_dim
        self.constrained, self.eps = constrained, epsilon
        self.name = "pg_constrained" if constrained else "pg"
        self.actor = _Actor(state_dim + D)
        self.critic = nn.Sequential(nn.Linear(D * state_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.lam = 0.0
        self.train_mode = False

    def _x(self, states):
        return torch.tensor(np.hstack([states, np.eye(self.D)]), dtype=torch.float32)

    def act(self, states):
        t0 = time.perf_counter()
        with torch.no_grad():
            mu, sd = self.actor(self._x(states))
            a = torch.normal(mu, sd) if self.train_mode else mu
        return self._ret(np.clip(a.numpy(), 0, 1), t0)

    def train(self, make_sim, iterations, episodes_per_iter, gamma=0.95, verbose=False):
        self.train_mode = True
        for it in range(iterations):
            batch = []
            viol = []
            for ep in range(episodes_per_iter):
                sim = make_sim(it * episodes_per_iter + ep)
                traj = []
                while not sim.done():
                    s = sim.state()
                    x = self._x(s)
                    mu, sd = self.actor(x)
                    dist = torch.distributions.Normal(mu, sd)
                    a = dist.sample()
                    y, R, _ = sim.step(np.clip(a.numpy(), 0, 1))
                    v = float(y[:, 4].mean())
                    viol.append(v)
                    traj.append((s, dist.log_prob(a).sum(), R.mean() - self.lam * v))
                G, rets = 0.0, []
                for _, _, rr in reversed(traj):
                    G = rr + gamma * G
                    rets.append(G)
                rets.reverse()
                batch += [(s, lp, g) for (s, lp, _), g in zip(traj, rets)]
            S = torch.tensor(np.stack([b[0].reshape(-1) for b in batch]), dtype=torch.float32)
            G = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            LP = torch.stack([b[1] for b in batch])
            V = self.critic(S).squeeze(-1)
            adv = (G - V).detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = -(LP * adv).mean() + 0.5 * ((V - G) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            if self.constrained:
                self.lam = max(0.0, self.lam + 0.5 * (np.mean(viol) - self.eps))
            if verbose:
                print(f"    PG iter {it + 1}/{iterations}  viol {np.mean(viol):.3f}  lambda {self.lam:.2f}")
        self.train_mode = False
        return self
