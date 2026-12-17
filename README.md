# Interference-Aware Causal Digital Twin Meshes with Exposure-Conditional Certification

Reference implementation for the manuscript *"Interference-Aware Causal Digital Twin Meshes with Exposure-Conditional Certification for Self-Governing Cloud–Edge Networks"* (V. M. Sivagami, M. K. Sandhya, V. Vidhya).

Several administrative domains of a cloud–edge substrate each run a twin agent that acts in the same control epoch. The interventions of neighbouring domains enter every local twin through an explicit **exposure** variable derived from routing. Each agent prices the exposure it emits, certifies its decisions conditionally on the exposure stratum, and combines neighbour declarations through a trust-weighted trimmed aggregate, so misreporting twins can do only bounded damage.

## Repository layout (flat)

| File | Content | Manuscript |
|---|---|---|
| `config.py` | all testbed and implementation settings | Tables III, IV |
| `sndlib_loader.py` | SNDlib native / TopoHub JSON topology and demand loader | Sec. V-A |
| `traces_5g.py` | 5G trace loader, CQI to spectral efficiency, temporal trace split | Sec. V-B |
| `substrate.py` | k-means domain partition, shortest-path routing, coupling matrix | Eq. (6) |
| `simulator.py` | analytic multi-domain simulator, reward, action summary, exposure map | Eqs. (1), (2), (5) |
| `twin.py` | heteroscedastic ensemble twin, training loss, sensitivities | Eqs. (10)–(12), (20) |
| `conformal.py` | exposure-conditional (Mondrian + localised weighted) conformal certifier | Eqs. (13)–(18) |
| `aggregation.py` | trimmed trust-weighted aggregation, influence bound, trust audit | Eqs. (25)–(27) |
| `agent.py` | rollout, externality price, relevance gate, excess risk, commitment, two-phase protocol | Eqs. (19), (21)–(24), (28)–(32); Alg. 2 |
| `baselines.py` | static, reactive, cooperative / constrained policy gradient, behaviour policy | Sec. V-C, V-D |
| `pipeline.py` | logging, twin fitting and calibration, episodes, closed-loop coverage, interference check | Alg. 1; Eq. (7) |
| `stats.py` | Wilcoxon + Holm, Cliff's delta, bootstrap CI, Friedman + Nemenyi | Sec. V-F |
| `run_experiments.py` | full experimental protocol | Sec. VI |
| `plots.py` | Figures 4–9 | Sec. VI |
| `fetch_data.py` | places the public datasets under `data/` | — |
| `test_smoke.py` | unit and end-to-end smoke tests | — |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. Everything runs on CPU.

## Data

Both data sources are public; no proprietary or personal data are used.

1. **Backbone topology and demands.** SNDlib instance `cost266` in native format, saved as `data/cost266.txt`. The transfer study also uses `germany50`, `india35`, `janos-us`, `nobel-eu` and `norway`. The files can be downloaded from SNDlib (https://sndlib.put.poznan.pl/) or obtained through the TopoHub repository (`pip install topohub`). TopoHub JSON files are accepted, but they carry no demand matrix, so a gravity model is used for them.
2. **Access measurements.** The 5G dataset of Raca et al. (ACM MMSys 2020):
   ```bash
   git clone https://github.com/uccmisl/5Gdataset data/5g
   ```

`python fetch_data.py` attempts both steps and reports anything still missing.

If a file is missing, the code falls back to a **synthetic** topology or synthetic traces and prints a warning. The fallback exists only so the pipeline can be tested without downloads. Numbers obtained with it do not correspond to the manuscript.

## Running

```bash
python test_smoke.py                       # unit + tiny end-to-end tests (about 1 min)
python run_experiments.py --quick          # reduced protocol, all stages (a few minutes)
python run_experiments.py                  # full protocol of Section V (several CPU hours)
python run_experiments.py --stages main,certification
```

Stages: `main`, `ablation`, `certification`, `gate`, `adversarial`, `transfer`, `interference`.

Outputs:

* `results/` – `table_main.csv`, `stats_reward.csv`, `stats_violation.csv`, `table_by_regime.csv`, `table_ablation.csv`, `table_certification.csv`, `table_gate_sweep.csv`, `table_adversarial.csv`, `table_transfer.csv`, `twin_fidelity.json`, `testbed.json`, `results.json`, fitted twins in `twins.pt`
* `figures/` – `fig4_main_comparison.png` … `fig9_adversarial_transfer.png`

## Protocol summary

* 400 logged episodes from a positivity-preserving behaviour policy (45 % state-independent uniform bases, 30 % perturbed nominal, 25 % reactive), followed by one round of on-policy refinement pooled across the three model-based controllers.
* Episode-level 70/15/15 split into fitting, calibration and holdout sets. The 5G traces are split temporally at trace level (earliest traces for fitting, latest for evaluation).
* Five regimes (slicing, migration, cascade, mobility surge, adversarial) × ten seeds = 50 matched blocks. Each seed fixes the trace assignment, offsets, failure realisation and the identity of compromised twins.
* Paired Wilcoxon signed-rank tests with Holm correction, Cliff's delta, bootstrap 95 % confidence intervals (20,000 resamples), Friedman test with Nemenyi critical difference.

## Reproducibility notes

The topology, demand matrix and access traces are measured. The queueing, compute and failure models that connect them are analytic, so only relative comparisons between controllers on the same substrate should be read as evidence. Absolute values depend on the dataset release, library versions and hardware. Inference is single-threaded by default (`--threads 1`) so that decision latencies are comparable across controllers.

## Citation

If this code is used, please cite the manuscript (see `CITATION.cff`) together with the datasets:

* S. Orlowski, R. Wessäly, M. Pióro, A. Tomaszewski, "SNDlib 1.0—Survivable network design library," *Networks*, 55(3), 2010. doi:10.1002/net.20371
* P. Jurkiewicz, "TopoHub: A repository of reference Gabriel graph and real-world topologies for networking research," *SoftwareX*, 24, 2023. doi:10.1016/j.softx.2023.101540
* D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan, "Beyond throughput, the next generation: A 5G dataset with channel and context metrics," *ACM MMSys*, 2020. doi:10.1145/3339825.3394938

## License

MIT, see `LICENSE`. The datasets keep the licences of their original distributors.
