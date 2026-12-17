"""
Provenance-robust aggregation and trust audit (Section IV-E).

Declarations are action summaries psi(a_j) released by neighbours. The exposure
estimate of domain r for coordinate d is the total coupling weight times a
coordinate-wise trimmed mean of the declared summaries, weighted by coupling
and trust (Eq. 25). Trimming removes beta_tr of the weight mass from each tail,
so the displacement a misreporting domain can cause is capped by the weight it
carries (Eq. 26). Trust decays when a declaration disagrees with the summary
that the domain's execution was later observed to carry (Eq. 27); below the
trust floor the declaration is replaced by that observed summary.
"""
import numpy as np

from config import SyncConfig


def trimmed_weighted_mean(values, weights, beta):
    w = np.asarray(weights, float)
    v = np.asarray(values, float)
    if w.sum() <= 0:
        return float(v.mean()) if v.size else 0.0
    o = np.argsort(v)
    v, w = v[o], w[o] / w.sum()
    lo, hi = beta, 1.0 - beta
    c0 = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    c1 = np.cumsum(w)
    keep = np.clip(np.minimum(c1, hi) - np.maximum(c0, lo), 0.0, None)
    if keep.sum() <= 1e-12:                      # degenerate: fall back to weighted median
        return float(v[np.searchsorted(c1, 0.5)])
    return float(np.sum(keep * v) / keep.sum())


def coupling_weights(r, omega, nu):
    """Weights per exposure coordinate: omega_{r,j} for coordinates 1 and 3,
    nu_j for the cloud-contention coordinate."""
    D = omega.shape[0]
    W = np.zeros((3, D))
    W[0], W[1], W[2] = omega[r], nu, omega[r]
    W[:, r] = 0.0
    return W


def aggregate_exposure(r, declared_psi, omega, nu, trust, cfg: SyncConfig, robust=True):
    """Eq. (25). declared_psi: D x 3 array (row r ignored)."""
    W = coupling_weights(r, omega, nu)
    others = [j for j in range(omega.shape[0]) if j != r]
    e = np.zeros(3)
    for d in range(3):
        c = W[d, others]
        if c.sum() <= 0:
            continue
        vals = declared_psi[others, d]
        if robust:
            e[d] = c.sum() * trimmed_weighted_mean(vals, c * np.asarray(trust)[others], cfg.trim_fraction)
        else:
            e[d] = float(np.sum(c * vals))
    return e


def influence_bound(r, compromised, omega, nu, trust, beta, diam=1.0):
    """Right-hand side of Eq. (26), per exposure coordinate."""
    W = coupling_weights(r, omega, nu)
    others = [j for j in range(omega.shape[0]) if j != r]
    K = [j for j in compromised if j != r]
    num = (W[:, K] * np.asarray(trust)[K]).sum(1) if K else np.zeros(3)
    den = (1 - 2 * beta) * (W[:, others] * np.asarray(trust)[others]).sum(1) + 1e-12
    return num / den * diam


class TrustLedger:
    """Trust scores pi_j held by every domain about every other domain."""

    def __init__(self, D, cfg: SyncConfig):
        self.cfg = cfg
        self.pi = np.ones((D, D))
        self.observed_psi = None

    def effective_declarations(self, r, declared_psi):
        """Replace declarations of distrusted neighbours by their observed summary."""
        out = declared_psi.copy()
        if self.observed_psi is not None:
            bad = self.pi[r] < self.cfg.trust_floor
            out[bad] = self.observed_psi[bad]
        return out

    def update(self, declared_psi, executed_psi):
        """Eq. (27), applied by every domain to every neighbour."""
        c = self.cfg
        mismatch = np.abs(declared_psi - executed_psi).max(1) > c.audit_tolerance   # per j
        self.pi = np.clip((1 - c.trust_rate) * self.pi + c.trust_rate * (1.0 - mismatch[None, :]), 0, 1)
        self.observed_psi = executed_psi.copy()
