"""Vegetation trend classes with a Hamed-Rao correction for serial correlation and a false-discovery-rate rule.

Same inputs, population and seven class rules as trends/trends_mann_kendall.py (annual GPP and short-vegetation
height 2000-2022, pixels that SANLC 2022 still maps as natural or secondary natural, Theil-Sen slope), but the
Mann-Kendall variance is corrected for autocorrelation (Hamed & Rao 1998, as pymannkendall.hamed_rao_modification_test:
ranks of the Sen-detrended series, lag-k autocorrelations kept only where |r_k| > 1.96/sqrt(n), variance scaled
by n/n* = 1 + 2/(n(n-1)(n-2)) * sum_k (n-k)(n-k-1)(n-k-2) r_k). The scaling factor is floored at 1 so that the
correction can only make the test more conservative: unfloored, chance negative r_k at n = 23 lift the
white-noise false-positive rate from 4.2% to 7.9%; floored it stays 4.2%, and AR(1) rho = 0.8 noise drops
from 41% to about 33%. Three class columns are written:
  traj_class   plain Mann-Kendall p < 0.05 (as trends_mann_kendall.py)
  traj_hr      Hamed-Rao p < 0.05
  traj_hr_fdr  Hamed-Rao p with Benjamini-Hochberg q < 0.05 across all pixels, per variable (GPP, height)
Class precedence: a significant decline in either variable overrides a rise in the other (GPP up + height down
-> class 6 "height down"), so pixels with opposite-sign trends count as declining.

Inputs: data/external/abandoned_ag_gpp_2000_2022_SA_filled.parquet;
  results/trajectory_gpp_svh.parquet (from trends_mann_kendall.py, for the agreement check printed at the end)
Outputs: results/trajectory_gpp_svh_hr.parquet (lon5, lat5, traj_class, traj_hr, traj_hr_fdr, gpp_p_hr, svh_p_hr)
Run: pixi run python workflow/trends/trends_hamed_rao.py
"""
import math
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit, prange

import paths
import shared

tr = paths.load_script("trends/trends_mann_kendall.py", "tr")


@njit(parallel=True, cache=True)
def mk_hamed_rao(Y):
    """Per row: Theil-Sen slope, plain Mann-Kendall p (as tr.mk_sen) and Hamed-Rao corrected p."""
    n, T = Y.shape
    npairs = T * (T - 1) // 2
    var0 = T * (T - 1) * (2 * T + 5) / 18.0
    crit = 1.96 / math.sqrt(T)
    slope = np.empty(n, np.float32)
    p0 = np.empty(n, np.float32)
    p1 = np.empty(n, np.float32)
    for i in prange(n):
        buf = np.empty(npairs, np.float32)
        S, k, bad = 0.0, 0, False
        for a in range(T - 1):
            for b in range(a + 1, T):
                d = Y[i, b] - Y[i, a]
                if d != d:
                    bad = True
                buf[k] = d / np.float32(b - a)
                k += 1
                if d > 0:
                    S += 1.0
                elif d < 0:
                    S -= 1.0
        if bad:
            slope[i], p0[i], p1[i] = np.nan, 1.0, 1.0
            continue
        sl = np.median(buf)
        slope[i] = sl
        # ranks of the detrended series (average ranks for ties)
        x = np.empty(T)
        for t in range(T):
            x[t] = Y[i, t] - sl * t
        order = np.argsort(x)
        r = np.empty(T)
        t = 0
        while t < T:
            u = t
            while u + 1 < T and x[order[u + 1]] == x[order[t]]:
                u += 1
            for v in range(t, u + 1):
                r[order[v]] = (t + u) / 2.0 + 1.0
            t = u + 1
        m = r.mean()
        den = 0.0
        for t in range(T):
            den += (r[t] - m) ** 2
        corr = 0.0
        if den > 0:
            for lag in range(1, T - 1):
                num = 0.0
                for t in range(T - lag):
                    num += (r[t] - m) * (r[t + lag] - m)
                rk = num / den
                if abs(rk) > crit:
                    corr += (T - lag) * (T - lag - 1) * (T - lag - 2) * rk
        nns = max(1.0, 1.0 + 2.0 / (T * (T - 1) * (T - 2)) * corr)   # conservative: never shrink the variance
        for j, v in enumerate((var0, var0 * nns)):
            if v <= 0:
                pv = 1.0
            else:
                sd = math.sqrt(v)
                z = (S - 1.0) / sd if S > 0 else ((S + 1.0) / sd if S < 0 else 0.0)
                pv = math.erfc(abs(z) / math.sqrt(2.0))
            if j == 0:
                p0[i] = pv
            else:
                p1[i] = pv
    return slope, p0, p1


def bh_reject(p, q=0.05):
    """Benjamini-Hochberg: boolean mask of rejected nulls."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    kmax = np.flatnonzero(ok).max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:kmax]] = True
    return rej


def main():
    t0 = time.time()
    pf = pq.ParquetFile(tr.RAW)
    cols = ["longitude", "latitude", "sanlc_2022"] + tr.GPP + tr.SVH
    out = []
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        keep = np.isin(t["sanlc_2022"].to_numpy(zero_copy_only=False), (1, 2))
        if not keep.any():
            continue
        t = t.filter(pa.array(keep))
        g = np.column_stack([t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in tr.GPP])
        s = np.column_stack([t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in tr.SVH])
        gs, gp0, gp1 = mk_hamed_rao(g)
        ss, sp0, sp1 = mk_hamed_rao(s)
        c0 = tr.classify(gs, gp0, ss, sp0)
        if rg % 30 == 0:
            print(f"row group {rg}/{pf.metadata.num_row_groups} ({time.time() - t0:.0f}s)", flush=True)
        out.append(pd.DataFrame({"lon5": np.round(t["longitude"].to_numpy(), 5),
                                 "lat5": np.round(t["latitude"].to_numpy(), 5), "traj_class": c0,
                                 "traj_hr": tr.classify(gs, gp1, ss, sp1), "gpp_slope": gs, "svh_slope": ss,
                                 "gpp_p_hr": gp1, "svh_p_hr": sp1}))
    d = pd.concat(out, ignore_index=True).drop_duplicates(["lon5", "lat5"]).reset_index(drop=True)
    rg_ = bh_reject(d.gpp_p_hr.to_numpy())
    rs_ = bh_reject(d.svh_p_hr.to_numpy())
    # BH as an indicator: p_eff = 0 where rejected, 1 otherwise, so classify() keeps its own rules
    d["traj_hr_fdr"] = tr.classify(d.gpp_slope.to_numpy(), np.where(rg_, 0.0, 1.0),
                                   d.svh_slope.to_numpy(), np.where(rs_, 0.0, 1.0))
    d.drop(columns=["gpp_slope", "svh_slope"]).to_parquet(paths.RESULTS / "trajectory_gpp_svh_hr.parquet",
                                                           index=False)
    old = pd.read_parquet(paths.RESULTS / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5", "traj_class"])
    m = d[["lon5", "lat5", "traj_class"]].merge(old, on=["lon5", "lat5"], suffixes=("", "_30"))
    print(f"plain-MK classes equal to trends_mann_kendall: {(m.traj_class == m.traj_class_30).mean():.6f} "
          f"({len(m):,} pixels)")
    for c in ("traj_class", "traj_hr", "traj_hr_fdr"):
        print(c, (np.bincount(d[c], minlength=8)[1:] / len(d)).round(4).tolist())
    print(f"{len(d):,} pixels ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
