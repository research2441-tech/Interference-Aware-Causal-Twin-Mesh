"""Figures for Section VI (Figs. 4 to 9), written as PNG at 300 dpi."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
LABEL = {"static": "Static", "reactive": "Reactive", "pg": "Coop. PG", "pg_constrained": "Constr. PG",
         "independent": "Indep. predictive", "uncoordinated": "Uncoord. twin",
         "unrestricted": "Unrestricted", "proposed": "Proposed", "plain_mean": "Plain weighted mean"}
COL = "#2b5c8a"
HL = "#c0392b"


def _ci(x):
    x = np.asarray(x)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main_comparison(per, path):
    names = list(per)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, q in enumerate(("reward", "violation")):
        m = [np.mean([b[q] for b in per[k]]) for k in names]
        e = [_ci([b[q] for b in per[k]]) for k in names]
        ax[i].bar(range(len(names)), m, yerr=e, capsize=2,
                  color=[HL if k == "proposed" else COL for k in names])
        ax[i].set_xticks(range(len(names)))
        ax[i].set_xticklabels([LABEL.get(k, k) for k in names], rotation=40, ha="right")
        ax[i].set_ylabel("Mean epoch reward" if q == "reward" else "Violation rate")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def by_regime(rows, regimes, path):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    keep = [r for r in rows if r["controller"] in ("static", "reactive", "independent", "uncoordinated", "proposed")]
    w = 0.8 / max(1, len(keep))
    for i, r in enumerate(keep):
        ax.bar(np.arange(len(regimes)) + i * w, [r[g] for g in regimes], w,
               label=LABEL.get(r["controller"], r["controller"]),
               color=HL if r["controller"] == "proposed" else plt.cm.Blues(0.35 + 0.15 * i))
    ax.set_xticks(np.arange(len(regimes)) + 0.4 - w / 2)
    ax.set_xticklabels([g.capitalize() for g in regimes])
    ax.set_ylabel("Mean epoch reward")
    ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def ablation(rows, path):
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    y = np.arange(len(rows))
    loss = [r["loss"] for r in rows]
    err = np.array([[r["loss"] - r["ci_lo"], r["ci_hi"] - r["loss"]] for r in rows]).T
    ax.barh(y, loss, xerr=err, color=COL, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r["element_removed"] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Reward lost when removed")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def certification(cov, path, score="unstandardised"):
    rows = [r for r in cov if r["score"] == score and r["stratum"] != "all"]
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.arange(len(rows))
    ax[0].plot(x, [r["marginal_coverage"] for r in rows], "o-", color=COL, label="Marginal")
    ax[0].plot(x, [r["conditional_coverage"] for r in rows], "s-", color=HL, label="Exposure-conditional")
    ax[0].axhline(0.9, ls="--", color="k", lw=0.8)
    ax[0].set_ylabel("Closed-loop coverage")
    ax[1].bar(x - 0.2, [r["marginal_width"] for r in rows], 0.4, color=COL, label="Marginal")
    ax[1].bar(x + 0.2, [r["conditional_width"] for r in rows], 0.4, color=HL, label="Exposure-conditional")
    ax[1].set_ylabel("Half-width (log ms)")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([r["stratum"] for r in rows])
        a.set_xlabel("Exposure stratum")
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def gate_frontier(sweep, path):
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    g = [s for s in sweep if s["kappa"] != "unrestricted"]
    ax.plot([s["bytes_per_epoch"] for s in g], [s["reward"] for s in g], "o-", color=HL, label="Relevance gate")
    for s in g:
        ax.annotate(f"κ={s['kappa']}", (s["bytes_per_epoch"], s["reward"]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    u = [s for s in sweep if s["kappa"] == "unrestricted"]
    if u:
        ax.plot(u[0]["bytes_per_epoch"], u[0]["reward"], "k^", label="Unrestricted exchange")
    ax.set_xlabel("Released bytes per epoch")
    ax.set_ylabel("Mean epoch reward")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def adversarial_transfer(adv_rows, tr_rows, path):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k in sorted({r["controller"] for r in adv_rows}):
        rr = [r for r in adv_rows if r["controller"] == k]
        ax[0].plot([r["n_adversarial"] for r in rr], [r["reward"] for r in rr], "o-",
                   label=LABEL.get(k, k), color=HL if k == "proposed" else None)
    ax[0].set_xlabel("Misreporting twins")
    ax[0].set_ylabel("Mean epoch reward")
    ax[0].set_title("(a)", loc="left")
    if adv_rows:
        ax[0].legend(frameon=False, fontsize=7)
    if tr_rows:
        keys = [k for k in tr_rows[0] if k != "topology"]
        w = 0.8 / len(keys)
        for i, k in enumerate(keys):
            ax[1].bar(np.arange(len(tr_rows)) + i * w, [r[k] for r in tr_rows], w, label=LABEL.get(k, k),
                      color=HL if k == "proposed" else plt.cm.Blues(0.3 + 0.15 * i))
        ax[1].set_xticks(np.arange(len(tr_rows)) + 0.4 - w / 2)
        ax[1].set_xticklabels([r["topology"] for r in tr_rows], rotation=20)
        ax[1].legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax[1].set_title("(b)", loc="left", pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
