"""
Exposure-conditional risk certification (Section IV-B).

  * nonconformity score, Eq. (13): standardised (or unstandardised) residual of
    the log-latency head on a calibration split disjoint from fitting at
    episode level
  * Mondrian cells on quantiles of the exposure index varsigma(e) = w^T e, Eq. (14)
  * localised weights inside a cell with mass reserved for the test point, Eq. (15)
  * weighted (1 - eps) quantile, Eq. (16), precomputed on a grid of index values
    so that certification at decision time is a table lookup
  * one-sided bounds for screening, Eq. (18)
"""
import numpy as np

from config import CertConfig


def weighted_quantile(scores, weights, level):
    """Smallest alpha with sum_i w_i 1{alpha_i <= alpha} >= level (Eq. 16).
    The residual weight (test-point mass) sits at +inf."""
    o = np.argsort(scores)
    cw = np.cumsum(weights[o])
    k = np.searchsorted(cw, level - 1e-12)
    return float(scores[o][k]) if k < len(scores) else float("inf")


class ExposureConditionalCertifier:
    def __init__(self, cfg: CertConfig = CertConfig(), index_weights=None, conditional=True):
        self.cfg = cfg
        self.w = np.ones(3) / 3 if index_weights is None else np.asarray(index_weights, float)
        self.conditional = conditional

    def index(self, E):
        return np.atleast_2d(E) @ self.w

    def score(self, y_lat, mu_lat, sd_lat):
        r = np.abs(y_lat - mu_lat)
        return r / sd_lat if self.cfg.standardised else r

    def fit(self, twin, S, A, E, Y):
        """Algorithm 1, lines 6-12."""
        cfg = self.cfg
        p = twin.predict(S, A, E)
        alpha = self.score(Y[:, 0], p["mu_y"][:, 0], p["sd_y"][:, 0])
        z = self.index(E)
        self.alpha, self.z = alpha, z
        n = len(alpha)
        self.marginal_q = float(np.quantile(alpha, min(1.0, np.ceil((n + 1) * (1 - cfg.epsilon)) / n),
                                            method="higher"))
        self.edges = np.quantile(z, np.linspace(0, 1, cfg.n_strata + 1))
        self.edges[0], self.edges[-1] = -np.inf, np.inf
        self.grid = np.linspace(np.quantile(z, 0.001), np.quantile(z, 0.999), cfg.grid_points)
        self.table = np.zeros((cfg.n_strata, cfg.grid_points))
        self.stratum_q = np.zeros(cfg.n_strata)
        for k in range(cfg.n_strata):
            m = (z >= self.edges[k]) & (z < self.edges[k + 1])
            ak, zk = alpha[m], z[m]
            if ak.size < 5:
                self.table[k] = self.marginal_q
                self.stratum_q[k] = self.marginal_q
                continue
            nk = ak.size
            self.stratum_q[k] = float(np.quantile(ak, min(1.0, np.ceil((nk + 1) * (1 - cfg.epsilon)) / nk),
                                                  method="higher"))
            for gi, zg in enumerate(self.grid):
                ker = np.exp(-np.abs(zk - zg) / cfg.bandwidth)
                wts = ker / (1.0 + ker.sum())                     # Eq. (15)
                q = weighted_quantile(ak, wts, 1 - cfg.epsilon)
                self.table[k, gi] = q if np.isfinite(q) else ak.max()
        return self

    def stratum(self, E):
        z = self.index(E)
        return np.clip(np.searchsorted(self.edges, z, side="right") - 1, 0, self.cfg.n_strata - 1)

    def quantile(self, E):
        """Certified quantile q_k(e) (table lookup), or the marginal quantile."""
        E = np.atleast_2d(E)
        if not self.conditional:
            return np.full(len(E), self.marginal_q)
        z = self.index(E)
        k = self.stratum(E)
        gi = np.clip(np.searchsorted(self.grid, z), 0, len(self.grid) - 1)
        return self.table[k, gi]

    def bounds(self, pred, E):
        """Eq. (18): upper bound on log-latency and lower bound on admitted fraction."""
        q = self.quantile(E)
        if self.cfg.standardised:
            lat_up = pred["mu_y"][:, 0] + q * pred["sd_y"][:, 0]
            adm_lo = pred["mu_y"][:, 1] - q * pred["sd_y"][:, 1]
        else:
            lat_up = pred["mu_y"][:, 0] + q
            # admitted-fraction bound keeps the standardised form (score defined on latency)
            adm_lo = pred["mu_y"][:, 1] - self.marginal_q_adm_scale() * pred["sd_y"][:, 1]
        return lat_up, adm_lo, q

    def marginal_q_adm_scale(self):
        return 1.2816  # one-sided Gaussian (1 - eps) multiplier for eps = 0.10

    def half_width(self, pred, E):
        q = self.quantile(E)
        return q * pred["sd_y"][:, 0] if self.cfg.standardised else q


def coverage_by_stratum(cert, lat_true, lat_up, E):
    k = cert.stratum(E)
    out = []
    for s in range(cert.cfg.n_strata):
        m = k == s
        out.append({"stratum": s + 1, "n": int(m.sum()),
                    "coverage": float(np.mean(lat_true[m] <= lat_up[m])) if m.any() else float("nan")})
    out.append({"stratum": "all", "n": int(len(k)), "coverage": float(np.mean(lat_true <= lat_up))})
    return out
