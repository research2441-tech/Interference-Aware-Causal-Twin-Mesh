"""
Access-side traces from a commercial 5G deployment.

Expected input: the public client-side 5G dataset of Raca et al. (ACM MMSys
2020), unpacked under data/5g/ with its original folder layout
(<application>/<Driving|Static>/*.csv). Columns used: Timestamp, CellID,
NetworkMode, CQI, DL_bitrate.

Each trace is aggregated to control epochs (10 s by default):
  * demand multiplier : epoch-mean downlink rate / median rate over the fit split
  * spectral efficiency: CQI mapped through 3GPP TS 38.214 Table 5.2.2.1-2
  * handovers          : number of serving-cell changes within the epoch
  * nr_share           : fraction of samples recorded in 5G (NR) mode

Traces are ordered by recording timestamp and split at trace level, the earliest
for fitting/calibration and the latest for evaluation (Section V-B).
If the dataset is absent, `synthetic_traces` produces heavy-tailed surrogate
traces for smoke tests only.
"""
import glob
import os
import warnings
from dataclasses import dataclass
from datetime import datetime

import numpy as np

# 3GPP TS 38.214 Table 5.2.2.1-2 (4-bit CQI, up to 64QAM): efficiency per CQI index
CQI_TO_SE = np.array([0.0, 0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766,
                      1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547])


@dataclass
class Trace:
    name: str
    start: float          # POSIX timestamp of the first sample
    vehicular: bool
    download: bool
    rate_kbps: np.ndarray  # per epoch
    se: np.ndarray
    handovers: np.ndarray
    nr_share: float

    @property
    def n_epochs(self):
        return len(self.rate_kbps)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _parse_time(s):
    for fmt in ("%Y.%m.%d_%H.%M.%S", "%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H:%M:%S"):
        try:
            return datetime.strptime(s.strip(), fmt).timestamp()
        except ValueError:
            continue
    return np.nan


def load_trace_csv(path, epoch_s=10.0):
    import csv
    rows = []
    with open(path, newline="", encoding="utf8", errors="ignore") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if len(rows) < epoch_s:
        return None
    t = np.array([_parse_time(r.get("Timestamp", "")) for r in rows])
    if np.all(np.isnan(t)):
        t = np.arange(len(rows), dtype=float)
    t = t - np.nanmin(t)
    t = np.where(np.isnan(t), np.nan_to_num(np.nanmax(t)), t)
    rate = np.array([_num(r.get("DL_bitrate")) for r in rows])
    cqi = np.array([_num(r.get("CQI")) for r in rows])
    cell = [r.get("CellID", "") for r in rows]
    mode = [str(r.get("NetworkMode", "")).upper() for r in rows]
    ep = (t // epoch_s).astype(int)
    # serving-cell change between consecutive samples, credited to the later sample's epoch
    change = np.zeros(len(rows))
    change[1:] = [float(a != b and bool(a) and bool(b)) for a, b in zip(cell[:-1], cell[1:])]
    n_ep = ep.max() + 1
    R, S, H = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    for e in range(n_ep):
        idx = np.where(ep == e)[0]
        if idx.size == 0:
            R[e], S[e] = np.nan, np.nan
            continue
        R[e] = np.nanmean(rate[idx]) if np.any(~np.isnan(rate[idx])) else np.nan
        c = cqi[idx]
        c = c[~np.isnan(c)]
        S[e] = np.mean(CQI_TO_SE[np.clip(c.astype(int), 0, 15)]) if c.size else np.nan
        H[e] = change[idx].sum()
    # forward-fill gaps
    for arr in (R, S):
        last = np.nanmedian(arr) if np.any(~np.isnan(arr)) else 1.0
        for i in range(len(arr)):
            if np.isnan(arr[i]):
                arr[i] = last
            last = arr[i]
    start = _parse_time(rows[0].get("Timestamp", "")) if rows else 0.0
    low = path.lower()
    return Trace(name=os.path.relpath(path), start=0.0 if np.isnan(start) else start,
                 vehicular="driving" in low, download="download" in low,
                 rate_kbps=np.maximum(R, 1.0), se=np.clip(S, 0.1523, 5.5547),
                 handovers=H, nr_share=float(np.mean([m in ("5G", "NR") for m in mode])))


def load_traces(data_dir="data/5g", epoch_s=10.0, min_epochs=6):
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    traces = []
    for p in files:
        tr = load_trace_csv(p, epoch_s)
        if tr is not None and tr.n_epochs >= min_epochs:
            traces.append(tr)
    traces.sort(key=lambda x: x.start)
    return traces


def synthetic_traces(n=82, seed=0, epochs=(120, 260)):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        veh = i % 4 != 0
        T = int(rng.integers(*epochs))
        base = rng.lognormal(np.log(900.0), 1.4)
        z = np.cumsum(rng.normal(0, 0.25, T))
        rate = np.maximum(1.0, base * np.exp(z - z.mean()) * rng.lognormal(0, 0.8, T))
        cqi = np.clip(np.round(10 + np.cumsum(rng.normal(0, 0.6, T)) * 0.3), 1, 15).astype(int)
        ho = rng.poisson(0.14 if veh else 0.02, T).astype(float)
        out.append(Trace(f"synthetic_{i:03d}", float(i), veh, bool(i % 3 == 0),
                         rate, CQI_TO_SE[cqi], ho, 0.8))
    return out


def get_traces(data_dir="data/5g", epoch_s=10.0, seed=0):
    tr = load_traces(data_dir, epoch_s)
    if tr:
        return tr, False
    warnings.warn(f"No 5G traces under {data_dir}/; using SYNTHETIC surrogate traces. "
                  f"Results will not correspond to the manuscript.")
    return synthetic_traces(seed=seed), True


def temporal_split(traces, n_fit=49):
    """Earliest traces for fitting/calibration, latest for evaluation."""
    n_fit = min(n_fit, max(1, int(round(0.6 * len(traces)))))
    return traces[:n_fit], traces[n_fit:]


def normalise(traces, reference):
    """Demand multiplier from the downlink rate relative to the median epoch rate of the
    reference (fit) traces. The rate spans more than two decades, so it is compressed by
    a 0.25 power and scaled so that a median epoch loads the mesh at 0.6 of the
    dimensioning demand; peaks saturate at 1.5."""
    med = float(np.median(np.concatenate([t.rate_kbps for t in reference])))
    for t in traces:
        t.demand_mult = np.clip(0.6 * (t.rate_kbps / med) ** 0.25, 0.2, 1.5)
    return med


def summary(traces):
    r = np.concatenate([t.rate_kbps for t in traces])
    s = np.concatenate([t.se for t in traces])
    h = np.concatenate([t.handovers for t in traces])
    return {"traces": len(traces), "vehicular": sum(t.vehicular for t in traces),
            "epochs": int(r.size), "rate_median_kbps": float(np.median(r)),
            "rate_p95_kbps": float(np.percentile(r, 95)), "rate_max_kbps": float(r.max()),
            "se_min": float(s.min()), "se_mean": float(s.mean()), "se_max": float(s.max()),
            "handover_mean": float(h.mean()), "handover_p99": float(np.percentile(h, 99))}
