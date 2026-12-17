"""
Statistical protocol (Section V-F): paired two-sided Wilcoxon signed-rank tests on
matched block means with Holm correction, Cliff's delta, bootstrap confidence
intervals of the mean paired difference, and the Friedman test with the Nemenyi
critical difference.
"""
import numpy as np
from scipy import stats as st


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def bootstrap_ci(diff, n=20000, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def wilcoxon_p(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.allclose(d, 0):
        return 1.0
    return float(st.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox").pvalue)


def compare_to_reference(blocks, reference, n_boot=20000):
    """blocks: dict controller -> array of block means (same block order)."""
    ref = np.asarray(blocks[reference])
    names = [k for k in blocks if k != reference]
    raw = [wilcoxon_p(ref, blocks[k]) for k in names]
    adj = holm(raw) if raw else []
    rows = []
    for k, p, pa in zip(names, raw, adj):
        d = ref - np.asarray(blocks[k])
        lo, hi = bootstrap_ci(d, n_boot)
        rows.append({"controller": k, "mean": float(np.mean(blocks[k])), "gain": float(d.mean()),
                     "gain_pct": float(100 * d.mean() / max(abs(np.mean(blocks[k])), 1e-9)),
                     "ci_lo": lo, "ci_hi": hi, "p_raw": p, "p_holm": float(pa),
                     "cliffs_delta": cliffs_delta(ref, blocks[k]), "wins": int((d > 0).sum()),
                     "n_blocks": int(len(d))})
    return rows


# Studentised range q_{0.05, k, inf} / sqrt(2) for the Nemenyi test (Demsar, 2006)
_NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
                9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354}


def friedman_nemenyi(blocks):
    names = list(blocks)
    X = np.column_stack([blocks[k] for k in names])       # n_blocks x k
    stat, p = st.friedmanchisquare(*[X[:, i] for i in range(X.shape[1])])
    ranks = np.apply_along_axis(lambda r: st.rankdata(-r), 1, X).mean(0)
    k, n = X.shape[1], X.shape[0]
    cd = _NEMENYI_Q05.get(k, 3.3) * np.sqrt(k * (k + 1) / (6.0 * n))
    return {"chi2": float(stat), "p": float(p), "critical_difference": float(cd),
            "mean_rank": dict(zip(names, map(float, ranks)))}
