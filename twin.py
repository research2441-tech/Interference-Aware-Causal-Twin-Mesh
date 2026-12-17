"""
Exposure-augmented twin model (Section IV-A).

Each domain holds an ensemble of M networks that share an architecture and
differ in initialisation and bootstrap resample. A member maps
x_r = [s_r, a_r, e_r] to a heteroscedastic Gaussian over the outcome vector
(Eq. 10) and has two more heads for the epoch reward and the next local state.
Members are evaluated together through batched (ensemble) linear layers.
Setting use_exposure=False drops e_r from the input, which gives the twin used
by the independent predictive controller and the fidelity comparison.
"""
import numpy as np
import torch
import torch.nn as nn

from config import TwinConfig
from simulator import A_DIM, E_DIM, Y_DIM

LOGVAR_MIN, LOGVAR_MAX = -8.0, 4.0


class EnsembleLinear(nn.Module):
    def __init__(self, M, d_in, d_out):
        super().__init__()
        self.w = nn.Parameter(torch.empty(M, d_in, d_out))
        self.b = nn.Parameter(torch.zeros(M, 1, d_out))
        for m in range(M):
            nn.init.kaiming_uniform_(self.w.data[m].T, a=5 ** 0.5)

    def forward(self, x):                      # x: M x B x d_in
        return torch.baddbmm(self.b, x, self.w)


class EnsembleNet(nn.Module):
    def __init__(self, M, d_in, d_s, width, layers):
        super().__init__()
        dims = [d_in] + [width] * layers
        self.body = nn.ModuleList(EnsembleLinear(M, a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.act = nn.SiLU()
        self.head_y = EnsembleLinear(M, width, 2 * Y_DIM)
        self.head_r = EnsembleLinear(M, width, 2)
        self.head_s = EnsembleLinear(M, width, d_s)

    def forward(self, x):
        h = x
        for lin in self.body:
            h = self.act(lin(h))
        y = self.head_y(h)
        r = self.head_r(h)
        mu_y, lv_y = y[..., :Y_DIM], y[..., Y_DIM:].clamp(LOGVAR_MIN, LOGVAR_MAX)
        mu_r, lv_r = r[..., :1], r[..., 1:].clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mu_y, lv_y, mu_r, lv_r, self.head_s(h)


class TwinEnsemble:
    def __init__(self, state_dim, use_exposure=True, cfg: TwinConfig = TwinConfig(), seed=0):
        self.cfg = cfg
        self.use_exposure = use_exposure
        self.d_s = state_dim
        self.d_in = state_dim + A_DIM + (E_DIM if use_exposure else 0)
        torch.manual_seed(seed)
        self.net = EnsembleNet(cfg.ensemble_size, self.d_in, state_dim, cfg.hidden_width, cfg.hidden_layers)
        self.M = cfg.ensemble_size
        self.seed = seed

    # ------------------------------------------------------------------ helpers
    def _x(self, S, A, E):
        parts = [S, A] + ([E] if self.use_exposure else [])
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def _norm_fit(self, X, Y, R, S1):
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        self.rm, self.rs = R.mean(), R.std() + 1e-6
        self.sm, self.ss = S1.mean(0), S1.std(0) + 1e-6

    # ------------------------------------------------------------------ fitting
    def fit(self, S, A, E, Y, R, S1, verbose=False):
        """Minimise Eq. (12) for every member on its own bootstrap resample."""
        cfg = self.cfg
        X = self._x(S, A, E)
        self._norm_fit(X, Y, R, S1)
        Xn = torch.tensor((X - self.xm) / self.xs)
        Yn = torch.tensor(((Y - self.ym) / self.ys).astype(np.float32))
        Rn = torch.tensor(((R - self.rm) / self.rs).astype(np.float32))[:, None]
        Sn = torch.tensor(((S1 - self.sm) / self.ss).astype(np.float32))
        n = len(Xn)
        g = np.random.default_rng(self.seed)
        boot = torch.tensor(np.stack([g.integers(0, n, n) for _ in range(self.M)]))
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = max(1, n // cfg.batch_size)
        self.net.train()
        for ep in range(cfg.epochs):
            perm = torch.tensor(np.stack([g.permutation(n) for _ in range(self.M)]))
            tot = 0.0
            for b in range(steps):
                idx = torch.gather(boot, 1, perm[:, b * cfg.batch_size:(b + 1) * cfg.batch_size])
                xb, yb, rb, sb = Xn[idx], Yn[idx], Rn[idx], Sn[idx]
                mu_y, lv_y, mu_r, lv_r, s_hat = self.net(xb)
                loss = (0.5 * (torch.exp(-lv_y) * (mu_y - yb) ** 2 + lv_y).sum(-1)
                        + 0.5 * (torch.exp(-lv_r) * (mu_r - rb) ** 2 + lv_r).sum(-1)
                        + cfg.next_state_weight * ((s_hat - sb) ** 2).sum(-1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            if verbose:
                print(f"    epoch {ep + 1}/{cfg.epochs}  loss {tot / steps:.4f}")
        self.net.eval()
        return self

    # ------------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict(self, S, A, E):
        """Ensemble moments of Eq. (11) in original units.
        Returns dict with mu_y, sd_y (B x 5), mu_r, sd_r (B,), s_next (B x d_s)."""
        X = self._x(np.atleast_2d(S), np.atleast_2d(A), np.atleast_2d(E))
        xn = torch.tensor((X - self.xm) / self.xs).unsqueeze(0).expand(self.M, -1, -1)
        mu_y, lv_y, mu_r, lv_r, s_hat = self.net(xn)
        mu_y = mu_y.numpy() * self.ys + self.ym
        var_y = np.exp(lv_y.numpy()) * self.ys ** 2
        mu_r = mu_r.numpy()[..., 0] * self.rs + self.rm
        var_r = np.exp(lv_r.numpy()[..., 0]) * self.rs ** 2
        s_next = s_hat.numpy() * self.ss + self.sm
        my = mu_y.mean(0)
        vy = (var_y + mu_y ** 2).mean(0) - my ** 2
        mr = mu_r.mean(0)
        vr = (var_r + mu_r ** 2).mean(0) - mr ** 2
        return {"mu_y": my, "sd_y": np.sqrt(np.maximum(vy, 1e-10)),
                "mu_r": mr, "sd_r": np.sqrt(np.maximum(vr, 1e-10)),
                "s_next": s_next.mean(0)}

    def sensitivity(self, s, a, e, eps=0.05):
        """Eq. (20): finite-difference sensitivity of the mean reward (g) and of
        the mean log-latency (h) to each exposure coordinate."""
        if not self.use_exposure:
            return np.zeros(E_DIM), np.zeros(E_DIM)
        E = np.tile(e, (E_DIM + 1, 1))
        E[1:] += eps * np.eye(E_DIM)
        p = self.predict(np.tile(s, (E_DIM + 1, 1)), np.tile(a, (E_DIM + 1, 1)), E)
        g = (p["mu_r"][1:] - p["mu_r"][0]) / eps
        h = (p["mu_y"][1:, 0] - p["mu_y"][0, 0]) / eps
        return g, h

    def state_dict(self):
        return {"net": self.net.state_dict(), "norm": (self.xm, self.xs, self.ym, self.ys,
                                                       self.rm, self.rs, self.sm, self.ss),
                "use_exposure": self.use_exposure}

    def load_state_dict(self, d):
        self.net.load_state_dict(d["net"])
        self.xm, self.xs, self.ym, self.ys, self.rm, self.rs, self.sm, self.ss = d["norm"]


def fidelity(twin, S, A, E, Y, R):
    """R^2 on log-latency and reward, median/mean absolute latency error (ms)."""
    p = twin.predict(S, A, E)
    def r2(t, f):
        return 1.0 - np.sum((t - f) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-12)
    lat_err = np.abs(np.exp(p["mu_y"][:, 0]) - np.exp(Y[:, 0]))
    return {"loglat_r2": r2(Y[:, 0], p["mu_y"][:, 0]), "reward_r2": r2(R, p["mu_r"]),
            "lat_err_median_ms": float(np.median(lat_err)), "lat_err_mean_ms": float(lat_err.mean()),
            "reward_err_mean": float(np.mean(np.abs(R - p["mu_r"])))}
