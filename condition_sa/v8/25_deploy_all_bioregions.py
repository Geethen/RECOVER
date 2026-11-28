"""v8 25: the deployed v8 score in every bioregion, judged with knndm folds + TWCV (raked) weights.

Deployed v8 (see FINDINGS / memory): good = naturals quieter (`iav`) than the 2nd percentile of
CROPLAND points; bad = mean of end-member DoRs from converted land (w = 1), adjacent-bioregion
naturals >= 10 km from a boundary (w = 1) and core NIAPS points (w = 1; only where the region
has >= 25 core-NIAPS points, otherwise the NIAPS term is dropped and the bad end is conv + adj).

Judged as 08 / 23 / 24: natural vs cropland, out of fold. knndm geographic folds of the labelled
points (natural + cropland) matched to the region's abandoned points; held-out points raked
(knndm.twcv_weights, Brenning & Suesse 2026, shrink 0.2) so their prediction-distance distribution
matches the abandoned points'. For every held-out fold the cropland cut, the pools and the NIAPS
points use the other folds only; refs within 3 km of a probe are removed.
Whitening is out of fold too: the shrunk whitener (and with it the adjacent-bioregion selection, which
is made in the whitened space) is refitted for every held-out fold on the natural + abandoned points
outside that fold. Abandoned points carry no fold and stay in every fit (unlabelled domain points);
built-up points never enter the whitener. A bioregion whose fold fits would have < MIN_WHITEN rows is not run.
Reference (good) pool of v8: stable naturals more than 3 km from every old-field pixel (2026-10-24; 58_).
Rules per region: baseline (all natural vs converted), v8 (strict; NaN where < 100 stable
naturals), v8_floor (as v8, but the 100 quietest naturals when the 2% cut leaves fewer).
95% intervals: bootstrap of 10 km cells (weights kept), 300 draws.
Output: v8/results/deploy_all_bioregions.parquet / .json
"""
import hashlib
import importlib.util
import json
import os
import time

from pathlib import Path as pathlib_Path

import numpy as np
import scipy
import pandas as pd
from scipy.stats import wilcoxon

import lib
from lib import EMB


def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


oc = load("12_other_cores.py", "oc")
from condition.folds import knndm_folds        # noqa: E402
from condition.whiten import fit_whitener, unit_rows      # noqa: E402
import knndm                                   # noqa: E402

OUT = lib.HERE / "results"
CUT, MIN_STABLE, MIN_NIAPS, NBOOT, CELL = 0.02, 25, 25, 300, 10_000.0      # MIN_STABLE 100 -> 25 on 2026-10-24
MIN_WHITEN = 500      # rows per fold fit: distance rank correlation with the full fit >= 0.98 (V8_SUMMARY.md); hard minimum is 66
RULES = ["baseline", "v8", "v8_floor"]
ONLY = [int(x) for x in os.environ.get("V8_ONLY", "").split(",") if x]     # restrict to these bioregions
# Bioregions not run for now, with the reason, so they can be fixed later (see V8_SUMMARY.md section 3).
# V8_NOSKIP=1 runs them anyway. The gate-failure group is also refused by `region()` itself.
SKIP = {
    **{b: "gate: too few cropland (< 40) and/or abandoned (< 20) points" for b in (5, 17, 18, 32, 33, 38, 65, 82, 88)},
    **{b: "TWCV effective sample size < 0.3: weighted AUC unreliable" for b in (11, 30, 86)},
}   # "expected stable naturals < 500 after the 2% cut" (28, 29, 74) dropped (user, 2026-10-24)
if os.environ.get("V8_NOSKIP") == "1":
    SKIP = {}
PROBE_SRC = os.environ.get("V8_PROBE_SOURCE", "")                             # score only probes with this `source`
# How the end-member DoRs are combined: min since 2026-10-19 (same default and override as deploy.AGG)
AGG = os.environ.get("V8_AGG", "min")
assert AGG in ("min", "mean"), AGG
SFX = os.environ.get("V8_SUFFIX", "")          # "_v2" = original + sample2 round 1
t0 = time.time()


def boot_ci(y, s, w, cell, rng):
    """95% interval of the weighted AUC, bootstrapping 10 km cells.

    Same draws from `rng` as the earlier version that rebuilt every resample and called sklearn's
    `roc_auc_score` (24,000 calls, 28% of the run); here the points are sorted by score once and a
    resample is a vector of per-cell multiplicities, so the AUC is a Mann-Whitney sum over tie groups.
    Agrees with `oc.wauc` on the resample to floating-point noise (checked against the old loop, see V8_SUMMARY.md).
    """
    ok = np.isfinite(s)
    y, s, w, cell = y[ok], s[ok], w[ok], cell[ok]
    u, inv = np.unique(cell, return_inverse=True)
    if len(u) < 5:
        return (np.nan, np.nan)
    o = np.argsort(s, kind="stable")
    ys, ss, ws, cs = y[o], s[o], w[o].astype(np.float64), inv[o]
    g = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1             # tie group of each sorted point
    ng = int(g[-1]) + 1
    pos, neg = ys.astype(np.float64), (~ys).astype(np.float64)
    v = []
    for _ in range(NBOOT):
        m = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[cs]
        if (m * ys).sum() < 5 or (m * ~ys).sum() < 5:                # same rule as oc.wauc
            v.append(np.nan)
            continue
        wm = ws * m
        Wp = np.bincount(g, weights=wm * pos, minlength=ng)
        Wn = np.bincount(g, weights=wm * neg, minlength=ng)
        v.append(float((Wp * (np.cumsum(Wn) - 0.5 * Wn)).sum() / (Wp.sum() * Wn.sum())))
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


# knndm folds + TWCV weights depend only on the coordinates and the seed, so they are cached on disk;
# the key includes a hash of the knndm and fold-builder sources, so editing either refits.
FOLD_CACHE = lib.HERE / "data" / "fold_cache"
_SRC = [*sorted(pathlib_Path(knndm.__file__).parent.glob("*.py")), pathlib_Path(__import__("condition.folds", fromlist=["x"]).__file__)]
SRC_HASH = hashlib.sha1(b"".join(p.read_bytes() for p in _SRC)).hexdigest()[:12]


def folds_and_weights(name, xy_lab, xy_aband):
    meta = f"|{lib.SEED}|{SRC_HASH}|{xy_lab.dtype}{xy_lab.shape}|{xy_aband.dtype}{xy_aband.shape}|np{np.__version__}|sp{scipy.__version__}"
    key = hashlib.sha1(xy_lab.tobytes() + b"|" + xy_aband.tobytes() + meta.encode()).hexdigest()[:16]
    f = FOLD_CACHE / f"{name}_{key}.npz"
    if f.exists():
        try:
            with np.load(f) as z:
                return z["fold"], int(z["k"]), float(z["W"]), z["weights"]
        except Exception:                                   # partial or corrupt file: recompute
            pass
    fr = knndm_folds(xy_lab, xy_aband, seed=lib.SEED)
    tw = knndm.twcv_weights(xy_lab, xy_aband, fr.fold)
    FOLD_CACHE.mkdir(exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")      # write aside, then rename: readers never see a partial file
    np.savez(tmp, fold=fr.fold, k=fr.k, W=fr.W, weights=tw.weights)
    os.replace(tmp, f)
    return np.asarray(fr.fold), int(fr.k), float(fr.W), np.asarray(tw.weights)


def region(name, target, df, oth_all, oth_u, adj, rng):
    t1 = time.time()
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < oc.MIN_LAB or crop.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND:
        return None
    X, xy = df[EMB].to_numpy(np.float32), df[["x", "y"]].to_numpy()
    keep_o = (oth_all["bioregion_id"] != target).to_numpy()
    oth = oth_all[keep_o].reset_index(drop=True)
    Xo_u, xyo = oth_u[keep_o], oth[["x", "y"]].to_numpy()          # unit rows: the first step of W(.) is fold-independent
    X_u = unit_rows(X)
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    use_niaps = int(core.sum()) >= MIN_NIAPS
    lab = np.flatnonzero(good | crop)
    fr_fold, fr_k, fr_W, tw_weights = folds_and_weights(name, xy[lab], xy[aband])
    fold = np.full(len(df), -1)
    fold[lab] = fr_fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw_weights
    n_fit = [int(((good | aband) & (fold != f)).sum()) for f in range(fr_k)]
    if min(n_fit) < MIN_WHITEN:
        print(f"{name:>18}: skipped (whitener fit would have {min(n_fit)} < {MIN_WHITEN} rows in a fold)", flush=True)
        return None
    probe = crop.copy()
    gi = np.flatnonzero(good)
    if PROBE_SRC and "source" in df:
        gi = gi[(df["source"].to_numpy()[gi] == PROBE_SRC)]
        probe &= (df["source"].to_numpy() == PROBE_SRC)
    probe[gi if len(gi) <= oc.PROBE_CAP else rng.choice(gi, oc.PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    iav = df["iav"].to_numpy(float)
    far = df["d_old_m"].to_numpy(float) > lib.EXCL_M     # reference pool: > 3 km from every old field (2026-10-24)
    S = {r: np.full(len(df), np.nan) for r in RULES}
    kept, floored, adj_n, niaps_f = [], 0, [], 0
    for f in range(fr_k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        W = fit_whitener(X[(good | aband) & (fold != f)], seed=lib.SEED)      # out-of-fold whitener
        Z, Zo = unit_rows((X_u - W.mu) @ W.W), unit_rows((Xo_u - W.mu) @ W.W)     # == W(X), W(Xo)
        sel, _ = oc.select_other(target, Z[good & (fold != f)], oth, Zo, adj, rng)
        ia = sel["D10_adj"]
        adj_n.append(len(ia))
        G = np.flatnonzero(good & (fold != f))
        Bi = np.flatnonzero((crop & (fold != f)) | built)
        tk = lambda idx: oc.topk(Z[q], xy[q], Z[idx], xy[idx])    # noqa: E731
        mB = oc.mk(tk(Bi))
        S["baseline"][q] = oc.dor(oc.mk(tk(G[far[G]])), mB)     # all naturals, same old-field rule
        cv = iav[crop & (fold != f)]
        st = G[(iav[G] <= np.nanquantile(cv, CUT)) & far[G]]
        kept.append(len(st) / len(G))
        used_n = False
        for rule in ("v8", "v8_floor"):
            g = st
            if len(g) < MIN_STABLE:
                if rule == "v8":
                    continue
            elif rule == "v8_floor":                    # enough stable naturals: the floor rule is the strict rule
                S[rule][q] = S["v8"][q]
                continue
            if len(g) < MIN_STABLE:
                Gf = G[far[G]]
                g = Gf[np.argsort(iav[Gf])[:MIN_STABLE]]
                floored += 1
            mG = oc.mk(tk(g))
            terms = [oc.dor(mG, mB)]
            if len(ia) >= lib.K:
                terms.append(oc.dor(mG, oc.mk(oc.topk(Z[q], xy[q], Zo[ia], xyo[ia]))))
            if use_niaps:
                cn = np.flatnonzero(core & (fold != f))
                if len(cn) >= lib.K:
                    terms.append(oc.dor(mG, oc.mk(tk(cn))))
                    used_n = True
            S[rule][q] = np.min(terms, axis=0) if AGG == "min" else np.mean(terms, axis=0)
        niaps_f += used_n
    m = probe & (fold >= 0)
    y = good[m]
    cell = (np.floor(xy[m, 0] / CELL) * 1e6 + np.floor(xy[m, 1] / CELL)).astype(np.int64)
    ess = knndm.weight_diagnostics(tw_weights)["ess_fraction"]
    rows = []
    for r in RULES:
        s = S[r][m]
        ci = boot_ci(y, s, wt[m], cell, np.random.default_rng(lib.SEED))
        rows.append({"region": name, "rule": r, "auc_twcv": oc.wauc(y, s, wt[m]), "ci_lo": ci[0], "ci_hi": ci[1],
                     "auc_unweighted": oc.wauc(y, s, np.ones(len(s))),
                     "scored_share": float(np.isfinite(s).mean()),
                     "n_natural": int(y.sum()), "n_crop": int((~y).sum()), "n_aband": int(aband.sum()),
                     "n_adj": int(len(ia)), "n_adj_min": int(min(adj_n)), "niaps_folds": int(niaps_f),
                     "n_core_niaps": int(core.sum()), "niaps_used": use_niaps,
                     "kept_share": float(np.mean(kept)), "folds_floored": floored, "k_folds": int(fr_k),
                     "knndm_W": float(fr_W), "ess_frac": float(ess)})
    b = rows[0]["auc_twcv"]
    for x in rows:
        x["d_vs_base"] = x["auc_twcv"] - b
    print(f"{name:>18}: nat {int(y.sum()):5d} crop {int((~y).sum()):5d} niaps {'Y' if use_niaps else '-'} "
          f"base {rows[0]['auc_twcv']:.3f} v8 {rows[1]['auc_twcv']:.3f} [{rows[1]['ci_lo']:.3f},{rows[1]['ci_hi']:.3f}] "
          f"floor {rows[2]['auc_twcv']:.3f} kept {np.mean(kept):.2f} ess {ess:.2f} ({time.time() - t1:.0f}s)", flush=True)
    return rows


def main():
    rng = np.random.default_rng(lib.SEED)
    R, D, ids, tf = oc.core_grid()
    adj = oc.adjacency(R, ids)
    N = pd.read_parquet(lib.HERE / "data" / f"national_points{SFX}.parquet")
    N = N.merge(pd.read_parquet(lib.HERE / "data" / "old_field_dist_v3.parquet"), on="pid", how="left")
    assert SFX == "_v3" and N["d_old_m"].notna().all(), "old-field distances exist for the v3 sample only (58_)"
    N = N.merge(pd.read_parquet(lib.HERE / "data" / f"niaps_national{SFX}.parquet")[["pid", "niaps_frac3"]], on="pid", how="left")
    N["niaps_frac3"] = N["niaps_frac3"].fillna(0.0)
    N["core_km"] = oc.core_km(N, R, D, ids, tf)
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    oth_u = unit_rows(oth_all[EMB].to_numpy(np.float32))
    rows = []
    for b, df in N.groupby("bioregion_id"):
        if ONLY and int(b) not in ONLY:
            continue
        if int(b) in SKIP:
            print(f"{int(b):>18}: skipped ({SKIP[int(b)]})", flush=True)
            continue
        r = region(str(int(b)), int(b), df.reset_index(drop=True), oth_all, oth_u, adj, rng)
        if r:
            rows += r
    Tb = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    Tb = Tb[(Tb["set"] == "national") & (Tb["bioregion_id"] == 20)].reset_index(drop=True)
    Tb = Tb.merge(pd.read_parquet(lib.HERE / "data" / "niaps.parquet")[["pid", "niaps_frac3"]], on="pid", how="left")
    Tb["niaps_frac3"] = Tb["niaps_frac3"].fillna(0.0)
    Tb = Tb.merge(pd.read_parquet(lib.HERE / "data" / "old_field_dist_points.parquet"), on="pid", how="left")
    if not ONLY or 20 in ONLY:
        r = region("20-thicket-blocks", 20, Tb, oth_all, oth_u, adj, rng)
        if r:
            rows += r
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / f"deploy_all_bioregions{SFX}_oofw{os.environ.get('V8_TAG', '')}.parquet", index=False)
    summ = []
    piv = res.pivot(index="region", columns="rule", values="auc_twcv")
    for ru in RULES:
        x = res[res["rule"] == ru]
        d = x["d_vs_base"].dropna() if ru != "baseline" else pd.Series(dtype=float)
        summ.append({"rule": ru, "n_scored": int(x["auc_twcv"].notna().sum()), "n_regions": int(len(x)),
                     "median_auc": float(x["auc_twcv"].median()), "mean_auc": float(x["auc_twcv"].mean()),
                     "min_auc": float(x["auc_twcv"].min()),
                     "median_d_base": float(d.median()) if len(d) else 0.0,
                     "better": int((d > 5e-4).sum()), "worse": int((d < -5e-4).sum()),
                     "worst": float(d.min()) if len(d) else 0.0,
                     "p_wilcoxon": float(wilcoxon(d).pvalue) if len(d) > 5 and (d != 0).any() else np.nan})
    Sm = pd.DataFrame(summ)
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(Sm.round(4).to_string(index=False))
    (OUT / f"deploy_all_bioregions{SFX}_oofw{os.environ.get('V8_TAG', '')}.json").write_text(
        json.dumps({"summary": Sm.to_dict("records"), "regions": res.to_dict("records")}, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
