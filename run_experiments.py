"""
End-to-end experimental protocol of Sections V and VI.

    python run_experiments.py                 # full protocol (several CPU hours)
    python run_experiments.py --quick         # reduced smoke run (minutes)
    python run_experiments.py --stages main,ablation

Outputs go to results/ (JSON and CSV tables, fitted models) and figures/.
"""
import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch

import pipeline as P
import plots
import stats
from agent import TwinMeshController
from baselines import (BehaviourPolicy, PolicyGradient, ReactiveController, StaticController,
                       static_grid_search)
from config import Config, quick_config
from simulator import MeshSimulator

ALL_STAGES = ("main", "ablation", "certification", "gate", "adversarial", "transfer", "interference")


def save_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced settings for a smoke run")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fig", default="figures")
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--threads", type=int, default=1, help="torch threads for inference")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    cfg = quick_config() if args.quick else Config()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.fig, exist_ok=True)
    jdump(cfg.as_dict(), f"{args.out}/config.json")
    t_start = time.time()

    # ------------------------------------------------------------------ world
    world = P.build_world(cfg, args.data_dir, seed=0)
    D = world.sub.D
    print(f"[world] {world.info['topology']}: {world.info['sites']} sites, {world.info['links']} links, "
          f"domains {world.info['domain_sizes']}, traces fit/eval {world.info['fit_traces']}/"
          f"{world.info['eval_traces']}"
          + ("  [SYNTHETIC topology]" if world.synthetic_topology else "")
          + ("  [SYNTHETIC traces]" if world.synthetic_traces else ""))
    jdump({**world.info, "synthetic_topology": world.synthetic_topology,
           "synthetic_traces": world.synthetic_traces}, f"{args.out}/testbed.json")

    # ------------------------------------------------------------------ logging
    print(f"[log] behaviour policy, {cfg.exp.log_episodes} episodes")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    log = P.collect_logs(world, cfg, lambda k: BehaviourPolicy(D, np.random.default_rng(1000 + k)),
                         cfg.exp.log_episodes, seed=1, verbose=True)
    corr = []
    for r in range(D):
        d = log.arrays(r)
        ns = 10   # measured state coordinates; the last four state entries are the lagged action
        c = np.corrcoef(np.hstack([d["S"][:, :ns], d["A"]]).T)[:ns, ns:]
        corr.append(np.nanmax(np.abs(c)))
    print(f"[log] {log.n()} transitions; max |corr(measured state, action)| = {max(corr):.3f}")

    # ------------------------------------------------------------------ static baseline
    print("[static] grid search on the fit split")
    levels = (0.3, 0.6, 0.9) if args.quick else (0.2, 0.4, 0.6, 0.8)
    nominal, _ = static_grid_search(lambda ep: P.make_sim(world, cfg, "slicing", 500 + ep, "fit"), D,
                                    levels=levels, episodes=1 if args.quick else 2,
                                    epochs=20 if args.quick else 60)
    print(f"[static] best profile {nominal}")

    # ------------------------------------------------------------------ twins
    def fit_all(log, tag):
        fit_e, cal_e, hold_e = P.split_episodes(log, cfg.exp.split, seed=0)
        tw_x = P.fit_twins(log, fit_e, cfg, use_exposure=True, seed=1, verbose=True)
        tw_n = P.fit_twins(log, fit_e, cfg, use_exposure=False, seed=2, verbose=True)
        ce_x = P.calibrate(tw_x, log, cal_e, cfg)
        ce_n = P.calibrate(tw_n, log, cal_e, cfg)
        fid = {"with_exposure": P.twin_fidelity(tw_x, ce_x, log, hold_e),
               "without_exposure": P.twin_fidelity(tw_n, ce_n, log, hold_e)}
        print(f"[twin:{tag}] log-latency R2 with/without exposure: "
              f"{fid['with_exposure']['loglat_r2']:.3f} / {fid['without_exposure']['loglat_r2']:.3f}")
        return tw_x, tw_n, ce_x, ce_n, (fit_e, cal_e, hold_e), fid

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tw_x, tw_n, ce_x, ce_n, splits, fid_before = fit_all(log, "before refinement")

    def controllers(tw_x, tw_n, ce_x, ce_n, sub=None):
        sub = sub or world.sub
        mk = lambda **kw: TwinMeshController(tw_x, copy.deepcopy(ce_x), sub, cfg, nominal=nominal, **kw)
        return {
            "proposed": mk(name="proposed"),
            "independent": TwinMeshController(tw_n, copy.deepcopy(ce_n), sub, cfg, nominal=nominal,
                                              use_exposure=False, coordinate=False, name="independent"),
            "uncoordinated": mk(coordinate=False, observe_realised=True, price=False, joint=False,
                                conditional=False, name="uncoordinated"),
            "unrestricted": mk(unrestricted=True, gate=False, name="unrestricted"),
        }

    # ------------------------------------------------------------------ on-policy refinement
    print(f"[refine] {cfg.exp.onpolicy_episodes} on-policy episodes per model-based controller")
    torch.set_num_threads(args.threads)
    ctr = controllers(tw_x, tw_n, ce_x, ce_n)
    start = max(log.episodes()) + 1
    for key in ("proposed", "independent", "uncoordinated"):
        P.collect_logs(world, cfg, lambda k, c=ctr[key]: c, cfg.exp.onpolicy_episodes, log=log,
                       start_ep=start, seed=2 + len(key))
        start = max(log.episodes()) + 1
    print(f"[refine] log now holds {log.n()} transitions")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tw_x, tw_n, ce_x, ce_n, splits, fid_after = fit_all(log, "after refinement")
    jdump({"before_refinement": fid_before, "after_refinement": fid_after}, f"{args.out}/twin_fidelity.json")
    torch.save({"with_exposure": [t.state_dict() for t in tw_x],
                "without_exposure": [t.state_dict() for t in tw_n], "nominal": nominal},
               f"{args.out}/twins.pt")
    torch.set_num_threads(args.threads)

    # ------------------------------------------------------------------ policy gradient
    print("[pg] training cooperative policy gradient (plain and constrained)")
    mk_fit = lambda ep: P.make_sim(world, cfg, ("slicing", "migration", "cascade", "mobility")[ep % 4],
                                   7000 + ep, "fit")
    pg = PolicyGradient(D, MeshSimulator.STATE_DIM, seed=0).train(
        mk_fit, cfg.exp.pg_iterations, cfg.exp.pg_episodes_per_iter)
    pgc = PolicyGradient(D, MeshSimulator.STATE_DIM, constrained=True, seed=1).train(
        mk_fit, cfg.exp.pg_iterations, cfg.exp.pg_episodes_per_iter)

    ctr = controllers(tw_x, tw_n, ce_x, ce_n)
    baseline_set = {"static": StaticController(nominal, D), "reactive": ReactiveController(D),
                    "pg": pg, "pg_constrained": pgc, "independent": ctr["independent"],
                    "uncoordinated": ctr["uncoordinated"], "unrestricted": ctr["unrestricted"],
                    "proposed": ctr["proposed"]}

    def evaluate(cset, regimes=cfg.exp.regimes, seeds=cfg.exp.seeds, n_adv=cfg.exp.n_adversarial,
                 cert_for=(), tag=""):
        per = {k: [] for k in cset}
        cert_rows = []
        for regime in regimes:
            for seed in seeds:
                adv = P.adversary_set(D, n_adv, seed) if regime == "adversarial" else ()
                for k, c in cset.items():
                    sim = P.make_sim(world, cfg, regime, seed=20_000 + seed, split="eval", adversaries=adv)
                    m, _, cr = P.run_episode(c, sim, cert_records=(k in cert_for))
                    m.update({"regime": regime, "seed": seed, "controller": k})
                    per[k].append(m)
                    cert_rows += cr
                print(f"  {tag}{regime:<12s} seed {seed}: " +
                      "  ".join(f"{k}={per[k][-1]['reward']:.3f}" for k in cset))
        return per, cert_rows

    results = {}
    # ------------------------------------------------------------------ main comparison
    if "main" in stages or "certification" in stages:
        print("[main] evaluating every controller over regimes x seeds")
        per, cert_rows = evaluate(baseline_set, cert_for=("proposed",))
        rows = [m for v in per.values() for m in v]
        save_csv(rows, f"{args.out}/main_blocks.csv")
        summ = []
        for k, v in per.items():
            summ.append({"controller": k, **{q: float(np.mean([m[q] for m in v])) for q in
                         ("reward", "violation", "latency_ms", "latency_p95_ms", "admitted", "served",
                          "energy", "bytes_per_epoch", "ms_per_epoch")}})
        save_csv(summ, f"{args.out}/table_main.csv")
        blocks = {k: np.array([m["reward"] for m in v]) for k, v in per.items()}
        viol = {k: np.array([m["violation"] for m in v]) for k, v in per.items()}
        cmp = stats.compare_to_reference(blocks, "proposed", cfg.exp.bootstrap_resamples)
        cmp_v = stats.compare_to_reference(viol, "proposed", cfg.exp.bootstrap_resamples)
        fr = stats.friedman_nemenyi(blocks)
        save_csv(cmp, f"{args.out}/stats_reward.csv")
        save_csv(cmp_v, f"{args.out}/stats_violation.csv")
        by_regime = [{"controller": k, **{rg: float(np.mean([m["reward"] for m in v if m["regime"] == rg]))
                                          for rg in cfg.exp.regimes}} for k, v in per.items()]
        save_csv(by_regime, f"{args.out}/table_by_regime.csv")
        results["main"] = {"summary": summ, "stats_reward": cmp, "stats_violation": cmp_v, "friedman": fr}
        plots.main_comparison(per, f"{args.fig}/fig4_main_comparison.png")
        plots.by_regime(by_regime, cfg.exp.regimes, f"{args.fig}/fig5_by_regime.png")
        print("[main] reward:", {r["controller"]: round(r["reward"], 3) for r in summ})

        if "certification" in stages:
            ce_u = P.calibrate(tw_x, log, splits[1], cfg, standardised=False)
            cov = P.closed_loop_coverage(cert_rows, ce_x, ce_u)
            save_csv(cov, f"{args.out}/table_certification.csv")
            results["certification"] = cov
            plots.certification(cov, f"{args.fig}/fig7_certification.png")

    # ------------------------------------------------------------------ ablation
    if "ablation" in stages:
        print("[ablation] removing one element at a time")
        mk = lambda **kw: TwinMeshController(tw_x, copy.deepcopy(ce_x), world.sub, cfg, nominal=nominal, **kw)
        abl = {"none (complete framework)": mk(name="complete"),
               "externality price": mk(price=False), "risk screen": mk(risk_screen=False),
               "exposure variable": TwinMeshController(tw_n, copy.deepcopy(ce_n), world.sub, cfg,
                                                       nominal=nominal, use_exposure=False),
               "joint admissibility check": mk(joint=False), "robust aggregation": mk(robust=False),
               "exposure-conditional calibration": mk(conditional=False), "relevance gate": mk(gate=False)}
        per, _ = evaluate(abl, tag="abl ")
        ref = np.array([m["reward"] for m in per["none (complete framework)"]])
        rows, raw = [], []
        for k, v in per.items():
            if k.startswith("none"):
                continue
            x = np.array([m["reward"] for m in v])
            d = ref - x
            lo, hi = stats.bootstrap_ci(d, cfg.exp.bootstrap_resamples)
            raw.append(stats.wilcoxon_p(ref, x))
            rows.append({"element_removed": k, "reward": x.mean(),
                         "violation": np.mean([m["violation"] for m in v]),
                         "bytes_per_epoch": np.mean([m["bytes_per_epoch"] for m in v]),
                         "loss": d.mean(), "ci_lo": lo, "ci_hi": hi})
        for r_, p in zip(rows, stats.holm(raw)):
            r_["p_holm"] = p
        rows.sort(key=lambda r_: -r_["loss"])
        save_csv(rows, f"{args.out}/table_ablation.csv")
        results["ablation"] = rows
        plots.ablation(rows, f"{args.fig}/fig6_ablation.png")

    # ------------------------------------------------------------------ relevance threshold sweep
    if "gate" in stages:
        print("[gate] sweeping the relevance threshold")
        sweep = []
        kappas = (0.0, 0.01, 0.02, 0.05, 0.1, 0.3)
        regs = ("slicing", "migration")
        for kap in kappas:
            c = copy.deepcopy(cfg)
            c.sync.relevance = kap
            ctl = TwinMeshController(tw_x, copy.deepcopy(ce_x), world.sub, c, nominal=nominal)
            per, _ = evaluate({"proposed": ctl}, regimes=regs, tag=f"kappa={kap} ")
            sweep.append({"kappa": kap, "reward": np.mean([m["reward"] for m in per["proposed"]]),
                          "bytes_per_epoch": np.mean([m["bytes_per_epoch"] for m in per["proposed"]])})
        per, _ = evaluate({"unrestricted": ctr["unrestricted"]}, regimes=regs, tag="unrestricted ")
        sweep.append({"kappa": "unrestricted", "reward": np.mean([m["reward"] for m in per["unrestricted"]]),
                      "bytes_per_epoch": np.mean([m["bytes_per_epoch"] for m in per["unrestricted"]])})
        save_csv(sweep, f"{args.out}/table_gate_sweep.csv")
        results["gate"] = sweep
        plots.gate_frontier(sweep, f"{args.fig}/fig8_gate_frontier.png")

    # ------------------------------------------------------------------ misreporting twins
    if "adversarial" in stages:
        print("[adversarial] varying the number of misreporting twins")
        mk = lambda **kw: TwinMeshController(tw_x, copy.deepcopy(ce_x), world.sub, cfg, nominal=nominal, **kw)
        cset = {"proposed": mk(name="proposed"), "plain_mean": mk(robust=False, name="plain_mean"),
                "uncoordinated": ctr["uncoordinated"]}
        adv_rows = []
        for n_adv in range(0, min(5, D)):
            per, _ = evaluate(cset, regimes=("adversarial",), n_adv=n_adv, tag=f"n_adv={n_adv} ")
            for k, v in per.items():
                adv_rows.append({"n_adversarial": n_adv, "controller": k,
                                 "reward": np.mean([m["reward"] for m in v])})
        save_csv(adv_rows, f"{args.out}/table_adversarial.csv")
        results["adversarial"] = adv_rows

    # ------------------------------------------------------------------ transfer
    if "transfer" in stages:
        print("[transfer] held-out topologies, no refitting and no recalibration")
        tr_rows = []
        for topo in cfg.exp.transfer_topologies:
            w2 = P.build_world(cfg, args.data_dir, topology=topo, seed=0)
            w2.fit_traces, w2.eval_traces = world.fit_traces, world.eval_traces
            c2 = controllers(tw_x, tw_n, ce_x, ce_n, sub=w2.sub)
            cset = {"static": StaticController(nominal, D), "reactive": ReactiveController(D),
                    "independent": c2["independent"], "uncoordinated": c2["uncoordinated"],
                    "proposed": c2["proposed"]}
            row = {"topology": topo}
            for k, c in cset.items():
                rs = []
                for seed in cfg.exp.seeds:
                    sim = P.make_sim(w2, cfg, "slicing", seed=30_000 + seed, split="eval")
                    rs.append(P.run_episode(c, sim)[0]["reward"])
                row[k] = float(np.mean(rs))
            tr_rows.append(row)
            print("  ", row)
        save_csv(tr_rows, f"{args.out}/table_transfer.csv")
        results["transfer"] = tr_rows
    if "adversarial" in stages or "transfer" in stages:
        plots.adversarial_transfer(results.get("adversarial", []), results.get("transfer", []),
                                   f"{args.fig}/fig9_adversarial_transfer.png")

    # ------------------------------------------------------------------ interference residual
    if "interference" in stages:
        print("[interference] empirical check of the approximate-neighbourhood-interference condition")
        res = P.interference_residual(world, cfg, n_pairs=80 if args.quick else 761)
        results["interference"] = res
        print("  ", res)

    results["runtime_s"] = time.time() - t_start
    jdump(results, f"{args.out}/results.json")
    print(f"[done] {results['runtime_s'] / 60:.1f} min; tables in {args.out}/, figures in {args.fig}/")


if __name__ == "__main__":
    main()
