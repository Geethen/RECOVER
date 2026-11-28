"""GPP + vegetation-height trajectory class for every abandoned pixel, by the existing method.

This is `code/scripts/processing/export_classification_geotiff.py` (the method behind
`trajectory_classification_30m.tif`): annual GPP and short-vegetation height (SVH), 2000-2022, per pixel
Mann-Kendall test (no tie correction, continuity-corrected Z, as in that script) and Theil-Sen slope,
alpha = 0.05, seven classes (1 both recovering = "improving", 2 GPP only, 3 SVH only, 4 stable,
5-7 degrading). Differences from the exported raster, on purpose:
  * NIAPS-invaded pixels are kept (the raster sets them to class 0), so invaded and not-invaded
    improving pixels can be compared;
  * the per-ecoregion z-scoring is skipped: it is a positive affine map of each series, which changes
    neither the Mann-Kendall S nor the sign of the Sen slope (checked against the original functions on
    a random sample below, identical classes).
A series with any missing year gets p = 1 (stable), as the original does (NaN S -> Z = 0).
Only pixels that SANLC 2022 still maps as natural or secondary natural (1, 2) are classified, as in
the raster. Kernel: numba, parallel over pixels.

Output: v8/results/trajectory_gpp_svh.parquet (lon5, lat5 = coordinates rounded to 5 decimals,
traj_class, gpp_slope, svh_slope, gpp_p, svh_p). Run: pixi run python v8/30_trajectory_gpp_svh.py
"""
import math
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit, prange
from scipy import stats

import lib

RAW = lib.HERE.parents[1] / "data" / "abandoned_ag_gpp_2000_2022_SA_filled.parquet"   # + re-extracted tiles (national/19_, 20_; 2026-10-18)
YEARS = list(range(2000, 2023))
GPP = [f"GPP_{y}" for y in YEARS]
SVH = [f"SVH_{y}" for y in YEARS]
ALPHA = 0.05


@njit(parallel=True, cache=True)
def mk_sen(Y):
    """Per row of Y (n, T): Theil-Sen slope and Mann-Kendall p (original's formulas)."""
    n, T = Y.shape
    npairs = T * (T - 1) // 2
    sigma = math.sqrt(T * (T - 1) * (2 * T + 5) / 18.0)
    slope = np.empty(n, np.float32)
    p = np.empty(n, np.float32)
    for i in prange(n):
        buf = np.empty(npairs, np.float32)
        S = 0.0
        k = 0
        bad = False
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
            slope[i] = np.nan
            p[i] = 1.0
            continue
        slope[i] = np.median(buf)
        if S > 0:
            z = (S - 1.0) / sigma
        elif S < 0:
            z = (S + 1.0) / sigma
        else:
            z = 0.0
        p[i] = math.erfc(abs(z) / math.sqrt(2.0))          # 2 * norm.sf(|z|)
    return slope, p


def classify(gs, gp, ss, sp):
    rec_g, deg_g = (gp < ALPHA) & (gs > 0), (gp < ALPHA) & (gs < 0)
    rec_s, deg_s = (sp < ALPHA) & (ss > 0), (sp < ALPHA) & (ss < 0)
    c = np.full(len(gs), 4, np.uint8)
    c[rec_g & rec_s] = 1
    c[rec_g & ~rec_s] = 2
    c[~rec_g & rec_s] = 3
    c[deg_g & deg_s] = 7
    c[deg_g & ~deg_s] = 5
    c[~deg_g & deg_s] = 6
    return c


def check_against_original(n=20000):
    """Same classes as export_classification_geotiff.mk_sen_batch + classify_combined (with its z-scoring)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("orig", lib.HERE.parents[1] / "scripts" / "processing" /
                                                  "export_classification_geotiff.py")
    src = open(spec.origin, encoding="utf-8").read().replace(r'Path(r"c:\Users\coach\myfiles\postdoc2\code")', "Path('.')")
    ns = {"__name__": "orig"}
    exec(compile(src, "orig", "exec"), ns)
    t = pq.ParquetFile(RAW).read_row_group(100, columns=["eco_id"] + GPP + SVH).to_pandas().head(n)
    g, s, eco = t[GPP].to_numpy(np.float32), t[SVH].to_numpy(np.float32), t["eco_id"].to_numpy()
    mine = classify(*mk_sen(g), *mk_sen(s))
    gz, sz = g.copy(), s.copy()
    for e in np.unique(eco):
        m = eco == e
        gz[m] = (g[m] - np.nanmean(g[m])) / (np.nanstd(g[m]) + 1e-9)
        sz[m] = (s[m] - np.nanmean(s[m])) / (np.nanstd(s[m]) + 1e-9)
    gs, gp = ns["mk_sen_batch"](gz)
    ss, sp = ns["mk_sen_batch"](sz)
    ref = ns["classify_combined"](gs, gp, ss, sp)
    print(f"check vs original on {len(ref):,} pixels: classes equal {float((mine == ref).mean()):.6f}; "
          f"distribution {np.bincount(ref, minlength=8)[1:].tolist()}", flush=True)
    assert (mine == ref).mean() > 0.9999


def main():
    t0 = time.time()
    check_against_original()
    pf = pq.ParquetFile(RAW)
    cols = ["longitude", "latitude", "sanlc_2022"] + GPP + SVH
    out = []
    n_in = 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        sl = t["sanlc_2022"].to_numpy(zero_copy_only=False)
        keep = np.isin(sl, (1, 2))
        if not keep.any():
            continue
        t = t.filter(pa.array(keep))
        n_in += t.num_rows
        g = np.column_stack([t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in GPP])
        s = np.column_stack([t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in SVH])
        gs, gp = mk_sen(g)
        ss, sp = mk_sen(s)
        out.append(pd.DataFrame({"lon5": np.round(t["longitude"].to_numpy(), 5), "lat5": np.round(t["latitude"].to_numpy(), 5),
                                 "traj_class": classify(gs, gp, ss, sp), "gpp_slope": gs, "svh_slope": ss,
                                 "gpp_p": gp, "svh_p": sp}))
        if rg % 20 == 0:
            print(f"row group {rg}/{pf.metadata.num_row_groups}: {n_in:,} natural pixels classified "
                  f"({time.time() - t0:.0f}s)", flush=True)
    d = pd.concat(out, ignore_index=True).drop_duplicates(["lon5", "lat5"])
    d.to_parquet(lib.HERE / "results" / "trajectory_gpp_svh.parquet", index=False)
    print(f"{len(d):,} pixels; classes {np.bincount(d['traj_class'], minlength=8)[1:].tolist()} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
