"""HCAS (CSIRO ClassicHCAS) benchmarking applied to AlphaEarth embeddings, tested on the national sample points
and the thicket expert labels, against v8.

ClassicHCAS (github.com/csiro/ClassicHCAS; R/ref_density.R, R/normalise.R, src/Benchmark.cpp, src/Helper.h):
  1 REM       "predicted RS": the remote-sensing signal a site should have given its environment, from a model
              fitted on reference (least-disturbed) sites. Here: an ExtraTrees multi-output model of the 64
              z-scored AEF bands from 27 environment covariates (34_env_covariates.py), fitted on the reference
              sites, predictions for the references themselves out of fold (5 folds of 10 km blocks).
  2 ref_density  2-D histogram over pairs of reference sites < 1,000 km apart of (L1 distance in predicted RS,
              L1 distance in observed RS); 5x5 Gaussian smoothing; each predicted-distance column normalised to
              sum 1, i.e. P(observed distance | predicted distance) among intact pairs. Bins: 400 per axis; the
              bin width is set per axis to the 99.5th percentile / 400 (HCAS uses one fixed 0.05 for its own
              scaled variables; AEF distances live on another scale).
  3 benchmark per target: reference sites within 200 km (and, as everywhere in v8, none within 3 km, which also
              drops the site itself); the k1 = 70 closest in predicted RS; each gets the density value of
              (its predicted distance, its observed distance) to the target; the k2 = 10 highest are kept and
              averaged with Gaussian weights exp(-(d_pred / lambda)^2), the weight of the highest value boosted
              by k2 (ClassicHCAS default boost = k2). lambda = median predicted distance of the 70 neighbours.
  4 calibrate piecewise linear: median raw score of cropland points -> 0, median raw score of the reference
              sites -> 1 (ClassicHCAS calibrates with expert x/y anchors; these are the analogous anchors here).
Reference sites = the v8 good pool, nationally: naturals quieter than the 2nd percentile of their bioregion's
cropland iav. Embedding year as given (contemporaneous).
Compared on the same points with v8 (deployed), the converted-land score, and its anchored version A (33_).
Output: v8/results/hcas_<year>.parquet / .json, v8/figures/hcas_<year>.png
Run: pixi run python v8/35_hcas.py 2025
"""
import importlib.util
import json
import sys
import time

import matplotlib
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.ndimage import convolve
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score

import deploy
import lib
from lib import EMB

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
# variants (not in ClassicHCAS; for the comparison): HCAS_PROB=tail uses P(obs distance >= d | predicted
# distance) instead of the density; HCAS_NPC=k projects observed and predicted RS on the first k principal
# components of the references' observed RS (ClassicHCAS works with a handful of RS layers, not 64).
import os  # noqa: E402
PROB, NPC = os.environ.get("HCAS_PROB", "density"), int(os.environ.get("HCAS_NPC", "0"))
TAG = ("" if PROB == "density" else "_tail") + (f"_pc{NPC}" if NPC else "")
R_DENS, R_BENCH, EXCL, K1, K2, NBIN = 1_000_000.0, 200_000.0, lib.EXCL_M, 70, 10, 400
t0 = time.time()
_s = importlib.util.spec_from_file_location("a1", lib.HERE / "20_autoresearch.py")
a1 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(a1)


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


# ----------------------------------------------------------------- data
env = pd.read_parquet(lib.HERE / "data" / "env_covariates.parquet")
ENV = [c for c in env.columns if c != "pid"]
E = pd.read_parquet(lib.HERE / "data" / f"emb_{YEAR}.parquet")
N = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet",
                    columns=["pid", "role", "bioregion_id", "x", "y", "cultivated_test", "iav", "block"])
N = deploy.with_old_dist(N)     # reference sites > 3 km from every old field, as the v8 good pool (2026-10-24)
N["grp"] = np.where(N.role == "good", "natural", np.where(N.role == "unlabelled", "abandoned",
                    np.where(N.cultivated_test.astype(bool), "cropland", "built-up")))
T = pd.read_parquet(lib.HERE / "data" / "test_points.parquet", columns=["pid", "consensus", "efg", "x", "y"])
T["grp"], T["block"] = "expert", None
P = pd.concat([N, T], ignore_index=True).merge(E, on="pid").merge(env, on="pid")
P = P[P[ENV].notna().all(1)].reset_index(drop=True)
ref = np.zeros(len(P), bool)
for b, d in P[P.grp.isin(["natural", "cropland"])].groupby("bioregion_id"):
    cv = d.loc[d.grp == "cropland", "iav"]
    if len(cv) >= 40:
        ref[d.index[(d.grp == "natural") & (d.iav <= np.nanquantile(cv, deploy.CUT))
                    & deploy.ref_rule(d)]] = True
log(f"{len(P):,} points with embedding + environment; {ref.sum():,} reference sites")

# observed RS: AEF bands z-scored on the reference sites
O = P[EMB].to_numpy(np.float64)
mu, sd = O[ref].mean(0), O[ref].std(0) + 1e-9
O = ((O - mu) / sd).astype(np.float32)
X = P[ENV].to_numpy(np.float32)

# ----------------------------------------------------------------- 1 REM
Pred = np.zeros_like(O)
ri = np.flatnonzero(ref)
blk = pd.factorize(P.loc[ref, "block"].fillna("na"))[0] % 5
mk = lambda: ExtraTreesRegressor(n_estimators=120, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0)  # noqa: E731
for f in range(5):
    m = mk().fit(X[ri[blk != f]], O[ri[blk != f]])
    Pred[ri[blk == f]] = m.predict(X[ri[blk == f]])
r2_oof = 1 - ((Pred[ri] - O[ri]) ** 2).sum(0) / ((O[ri] - O[ri].mean(0)) ** 2).sum(0)
m = mk().fit(X[ri], O[ri])
Pred[~ref] = m.predict(X[~ref])
log(f"REM fitted; out-of-fold R2 over the 64 bands: median {np.median(r2_oof):.2f} (range {r2_oof.min():.2f}..{r2_oof.max():.2f})")
xy = P[["x", "y"]].to_numpy(np.float64)
if NPC:
    _, _, Vt = np.linalg.svd(O[ref] - O[ref].mean(0), full_matrices=False)
    V = Vt[:NPC].T.astype(np.float32)
    O, Pred = np.ascontiguousarray(O @ V), np.ascontiguousarray(Pred @ V)

# ----------------------------------------------------------------- 2 reference density
rng = np.random.default_rng(0)
s = rng.choice(ri, min(9000, len(ri)), replace=False)
pp, oo = [], []
for a in range(0, len(s), 100):
    A = s[a:a + 100]
    g = np.sqrt(((xy[A, None, :] - xy[None, s, :]) ** 2).sum(-1))
    dp = np.abs(Pred[A, None, :] - Pred[None, s, :]).sum(-1)
    do = np.abs(O[A, None, :] - O[None, s, :]).sum(-1)
    iu = (g < R_DENS) & (np.arange(a, a + len(A))[:, None] < np.arange(len(s))[None, :])
    pp.append(dp[iu]); oo.append(do[iu])
pp, oo = np.concatenate(pp), np.concatenate(oo)
bw_p, bw_o = np.quantile(pp, 0.995) / NBIN, np.quantile(oo, 0.995) / NBIN
H, _, _ = np.histogram2d(pp, oo, bins=NBIN, range=[[0, bw_p * NBIN], [0, bw_o * NBIN]])
g1 = np.exp(-0.5 * np.arange(-2, 3) ** 2)
K = np.outer(g1, g1) / np.outer(g1, g1).sum()
H = convolve(H, K, mode="constant")
DENS = (H / np.maximum(H.sum(1, keepdims=True), 1e-12)).astype(np.float64)    # rows = predicted-distance bins
if PROB == "tail":
    DENS = np.ascontiguousarray(np.cumsum(DENS[:, ::-1], axis=1)[:, ::-1])       # P(obs >= d | pred bin)
log(f"reference density from {len(pp):,} pairs; bin widths pred {bw_p:.3f} obs {bw_o:.3f}")


# ----------------------------------------------------------------- 3 benchmark
@njit(parallel=True, cache=True)
def bench(Pt, Ot, xyt, Pr, Or, xyr, dens, bwp, bwo, k1, k2, lam, r2max, r2min):
    n = Pt.shape[0]
    nb = dens.shape[0]
    out = np.full(n, np.nan)
    for i in prange(n):
        bd = np.full(k1, np.inf)
        bj = np.full(k1, -1, np.int64)
        for j in range(Pr.shape[0]):
            dx = xyt[i, 0] - xyr[j, 0]
            dy = xyt[i, 1] - xyr[j, 1]
            g2 = dx * dx + dy * dy
            if g2 > r2max or g2 <= r2min:
                continue
            d = 0.0
            for c in range(Pt.shape[1]):
                d += abs(Pt[i, c] - Pr[j, c])
            if d < bd[k1 - 1]:
                p = k1 - 1
                while p > 0 and bd[p - 1] > d:
                    bd[p] = bd[p - 1]
                    bj[p] = bj[p - 1]
                    p -= 1
                bd[p] = d
                bj[p] = j
        m = 0
        probs = np.empty(k1)
        dps = np.empty(k1)
        for t in range(k1):
            j = bj[t]
            if j < 0:
                break
            do = 0.0
            for c in range(Ot.shape[1]):
                do += abs(Ot[i, c] - Or[j, c])
            a = min(int(bd[t] / bwp), nb - 1)
            b = min(int(do / bwo), nb - 1)
            probs[m] = dens[a, b]
            dps[m] = bd[t]
            m += 1
        if m == 0:
            continue
        order = np.argsort(-probs[:m])
        kk = min(k2, m)
        ws = 0.0
        ps = 0.0
        for t in range(kk):
            u = order[t]
            w = np.exp(-(dps[u] / lam) ** 2) * (k2 if t == 0 else 1.0)
            ws += w
            ps += w * probs[u]
        if ws > 0:
            out[i] = ps / ws
    return out


Pr, Or, xyr = Pred[ri], O[ri], xy[ri]
# lambda: median predicted distance to the 70 closest references, on a sample of targets
smp = rng.choice(len(P), 400, replace=False)
dsm = np.abs(Pred[smp, None, :] - Pr[None, rng.choice(len(ri), 6000, replace=False), :]).sum(-1)
LAM = float(np.median(np.sort(dsm, 1)[:, :K1]))
from scipy.spatial import cKDTree   # noqa: E402
tr = cKDTree(xyr)
CELL = 50_000.0
fx, fy = np.floor(xy[:, 0] / CELL).astype(np.int64), np.floor(xy[:, 1] / CELL).astype(np.int64)
key = pd.Series(np.arange(len(P))).groupby([fx, fy]).indices
raw = np.full(len(P), np.nan)
for (cx, cy), t in key.items():
    ctr = np.array([(cx + 0.5) * CELL, (cy + 0.5) * CELL])
    cj = np.asarray(tr.query_ball_point(ctr, R_BENCH + CELL * 0.71), np.int64)
    if not len(cj):
        continue
    raw[t] = bench(Pred[t], O[t], xy[t], Pr[cj], Or[cj], xyr[cj], DENS, bw_p, bw_o, K1, K2, LAM,
                   R_BENCH ** 2, EXCL ** 2)
log(f"lambda {LAM:.3f}; {len(key)} 50 km cells")
P["hcas_raw"] = raw
lo = np.nanmedian(raw[(P.grp == "cropland").to_numpy()])
hi = np.nanmedian(raw[ref])
P["hcas"] = np.interp(raw, [lo, hi], [0, 1], left=np.nan, right=np.nan)
P.loc[raw < lo, "hcas"] = (raw[raw < lo] - lo) / (hi - lo)
P.loc[raw > hi, "hcas"] = 1 + (raw[raw > hi] - hi) / (hi - lo)
log(f"benchmarked {np.isfinite(raw).sum():,} points; calibration anchors raw {lo:.5f} -> 0, {hi:.5f} -> 1")

# ----------------------------------------------------------------- comparison with v8
S = pd.read_parquet(lib.HERE / "results" / f"national_scored_{YEAR}.parquet", columns=["pid", "dor", "dor_conv"])
X8 = pd.read_parquet(lib.HERE / "results" / "expert_years_scores.parquet")
X8 = X8[(X8.set == "test") & (X8.year == YEAR)][["pid", "dor", "dor_conv"]]
P = P.merge(pd.concat([S, X8]), on="pid", how="left")
par = json.loads((lib.HERE / "results" / f"rescale_{YEAR}.json").read_text())["params"]
lo_a = P.bioregion_id.map({int(k): v["A_lo"] for k, v in par.items()})
hi_a = P.bioregion_id.map({int(k): v["A_hi"] for k, v in par.items()})
P.loc[P.grp == "expert", "bioregion_id"] = 20
lo_a = lo_a.fillna(par["20"]["A_lo"]).where(P.grp != "expert", par["20"]["A_lo"])
hi_a = hi_a.fillna(par["20"]["A_hi"]).where(P.grp != "expert", par["20"]["A_hi"])
P["A"] = (P.dor_conv - lo_a) / (hi_a - lo_a)
P.loc[P.bioregion_id.isin(list(deploy.SKIP)) & (P.grp != "expert"), "A"] = np.nan
SC = ["hcas", "dor", "dor_conv", "A"]
nat = P[(P.grp != "expert") & ~P.bioregion_id.isin(list(deploy.SKIP))]
res = {"year": YEAR, "variant": {"prob": PROB, "npc": NPC}, "n_reference": int(ref.sum()), "rem_oof_r2_median": float(np.median(r2_oof)),
       "lambda": LAM, "bin_width_pred": bw_p, "bin_width_obs": bw_o, "anchors_raw": [lo, hi], "scores": {}}
for s_ in SC:
    z = nat.dropna(subset=[s_])
    r = {"median": z.groupby("grp")[s_].median().round(3).to_dict()}
    for a, b in (("natural", "cropland"), ("natural", "built-up"), ("abandoned", "cropland"), ("natural", "abandoned")):
        w = z[z.grp.isin([a, b])]
        r[f"pooled_auc_{a}_vs_{b}"] = round(float(roc_auc_score(w.grp == a, w[s_])), 4)
    per = []
    for b, d in z.groupby("bioregion_id"):
        w = d[d.grp.isin(["natural", "cropland"])]
        if w.grp.nunique() == 2 and len(w) > 40:
            per.append(roc_auc_score(w.grp == "natural", w[s_]))
    r["median_bioregion_auc_natural_vs_cropland"] = round(float(np.median(per)), 4)
    ex = P[(P.grp == "expert") & P.consensus.isin(lib.CLS)].dropna(subset=[s_])
    ev = a1.Evaluator(ex.consensus.to_numpy(), ex.efg.fillna("NA").to_numpy())
    r["expert_J_test"] = round(ev.J(ex[s_].to_numpy()), 4)
    r["expert_median"] = P[P.grp == "expert"].groupby("consensus")[s_].median().round(3).to_dict()
    res["scores"][s_] = r
P[["pid", "grp", "bioregion_id", "consensus", "hcas_raw", "hcas"]].to_parquet(lib.HERE / "results" / f"hcas_{YEAR}{TAG}.parquet", index=False)
(lib.HERE / "results" / f"hcas_{YEAR}{TAG}.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))

# ----------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
cat = {"natural": "#1baf7a", "abandoned": "#2a78d6", "built-up": "#8a8984", "cropland": "#eb6834"}
ecl = ["intact", "moderate", "severe", "transformed"]
for k, (s_, nm) in enumerate((("hcas", "HCAS on AEF (calibrated)"), ("dor", "v8 deployed"),
                              ("dor_conv", "v8 converted-land term"), ("A", "A anchored"))):
    a = ax[0, k]
    bp = a.boxplot([nat.loc[nat.grp == g, s_].dropna() for g in cat], patch_artist=True, showfliers=False,
                   whis=(5, 95), widths=0.6, medianprops={"color": "#0b0b0b"})
    for p_, c in zip(bp["boxes"], cat.values()):
        p_.set_facecolor(c)
    a.set_xticks(range(1, 5), list(cat), rotation=20)
    r = res["scores"][s_]
    a.set_title(f"{nm}\nAUC nat/crop {r['pooled_auc_natural_vs_cropland']:.3f}, aband/crop "
                f"{r['pooled_auc_abandoned_vs_cropland']:.3f}", loc="left", fontsize=9)
    a = ax[1, k]
    ex = P[P.grp == "expert"]
    bp = a.boxplot([ex.loc[ex.consensus == c, s_].dropna() for c in ecl], patch_artist=True, showfliers=False,
                   whis=(5, 95), widths=0.6, medianprops={"color": "#0b0b0b"})
    for p_ in bp["boxes"]:
        p_.set_facecolor("#9db4d6")
    a.set_xticks(range(1, 5), ecl, rotation=20)
    a.set_title(f"Thicket expert test points: J {r['expert_J_test']:.3f}", loc="left", fontsize=9)
for a in ax.ravel():
    a.grid(axis="y", color="#e6e5e1")
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"HCAS (ClassicHCAS method) on AlphaEarth vs v8, national sample points and expert labels ({YEAR})")
fig.savefig(lib.HERE / "figures" / f"hcas_{YEAR}{TAG}.png", dpi=140)
log("done")
