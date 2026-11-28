"""National 2022 Degree-of-Recovery scoring at point grain, per bioregion.

Same estimator as the SA pilot's 04_condition.py, adapted to points:
  * metric      : shrunk-whitened cosine (condition.whiten.fit_whitener, shrink 0.2),
                  fitted on the bioregion's UNLABELLED (abandoned) points only
  * DoR         : m_bad / (m_good + m_bad), m = mean cosine distance to the k=25 nearest
  * good, local : the LOCAL_N nearest natural points 3-50 km from the probe
                  (the pilot's 32 donor stands x <=60 px each ~ 1,920 pixels)
  * good, global: a fixed sample of the bioregion's natural points (cap GLOBAL_CAP)
  * bad         : a fixed sample of the bioregion's cropland + built-up points (cap BAD_CAP),
                  pooled per bioregion as the pilot pools per type
  * exclusion   : no reference point within 3 km of the probe, in ANY pool -- this is
                  also what keeps a scored natural/cropland point out of its own pool

Probes are processed in TILE_M square tiles; a pool point is excluded when it lies
within 3 km + the tile half-diagonal of the tile centre, which guarantees >= 3 km
from every probe in the tile (slightly more for probes near the tile centre).

Thresholds: Youden J on natural (good) vs cropland (cultivated_test) points of the
same bioregion. A labelled point is classified by the threshold fitted WITHOUT its
knndm fold (condition.folds: geographic folds of the labelled points, matched to
the abandoned points' distance to the nearest label; hierarchical clustering up to
10,000 labelled points, kmeans above). An abandoned point carries no label into
any fit and is classified by the threshold fitted on all labels -- the final
model. At point grain there is no bootstrap interval, so a point is
good_condition / poor_condition only. The 50 km grid `block` column is kept for
03_summarise.py's spatial resampling of the abandoned-share intervals.

Output: national/data/scores.parquet, national/data/thresholds.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline" / "src"))
from condition import _kernels                                  # noqa: E402
from condition.folds import KNNDM_K, knndm_folds                 # noqa: E402
from condition.score import (calibrate_threshold_blocked,        # noqa: E402
                             threshold_for_folds)
from condition.whiten import fit_whitener                       # noqa: E402

K = 25
EXCLUDE_M = 3_000
MAX_LOCAL_M = 50_000
LOCAL_N = 1_920
GLOBAL_CAP = 20_000
BAD_CAP = 10_000
SCORE_REF_CAP = 20_000          # natural / converted points scored per bioregion (for AUC + threshold)
MIN_UNLAB_WHITEN = 200
TILE_M = 4_000
BLOCK_M = 50_000
SEED = 42
EPS = 1e-12
EMB = [f"A{i:02d}" for i in range(64)]
R_EX = EXCLUDE_M + TILE_M * np.sqrt(2) / 2


def topk_mean(sims: np.ndarray, k: int) -> np.ndarray:
    """Mean cosine distance to the k most similar columns (rows = probes)."""
    if sims.shape[1] < k:
        return np.full(sims.shape[0], np.nan, np.float32)
    if _kernels.AVAILABLE:
        return _kernels.topk_mean_rows(np.ascontiguousarray(sims, dtype=np.float32), k)
    part = -np.partition(-sims, k - 1, axis=1)[:, :k]
    return (1.0 - part).mean(axis=1).astype(np.float32)


def score_bioregion(df: pd.DataFrame, whiten_fallback, rng: np.random.Generator, whitener=None,
                    ref_cap: int | None = None) -> pd.DataFrame:
    """Score one bioregion (one year of embeddings in df[EMB]).

    `whitener`, when given, is used as is (the per-year runs fit it once per
    bioregion over all years, as the pilot does per type). Rows with role "probe"
    (e.g. expert plots) are scored but never enter a pool or the whitener fit.
    `ref_cap` overrides SCORE_REF_CAP for how many reference points are scored.
    """
    unl = df["role"].to_numpy() == "unlabelled"
    if whitener is not None:
        W, w_src = whitener, "given"
    elif unl.sum() >= MIN_UNLAB_WHITEN:
        W = fit_whitener(df.loc[unl, EMB].to_numpy(np.float32), seed=SEED)
        w_src = "bioregion"
    else:
        W, w_src = whiten_fallback, "national"
    Z = W(df[EMB].to_numpy(np.float32))
    xy = df[["x", "y"]].to_numpy()
    role = df["role"].to_numpy()

    g_idx = np.flatnonzero(role == "good")
    b_idx = np.flatnonzero(role == "bad")
    if len(g_idx) < K or len(b_idx) < K:
        return pd.DataFrame()
    gs = g_idx if len(g_idx) <= GLOBAL_CAP else np.sort(rng.choice(g_idx, GLOBAL_CAP, replace=False))
    bs = b_idx if len(b_idx) <= BAD_CAP else np.sort(rng.choice(b_idx, BAD_CAP, replace=False))
    g_tree, gs_tree, bs_tree = cKDTree(xy[g_idx]), cKDTree(xy[gs]), cKDTree(xy[bs])
    gs_T = np.ascontiguousarray(Z[gs].T)
    bs_T = np.ascontiguousarray(Z[bs].T)

    # Who gets scored: every abandoned point, plus a capped sample of each reference role.
    rc = SCORE_REF_CAP if ref_cap is None else ref_cap

    def cap(ix):
        return ix if len(ix) <= rc else rng.choice(ix, rc, replace=False)
    ct = df["cultivated_test"].to_numpy().astype(bool)
    s_idx = np.unique(np.concatenate([
        np.flatnonzero(unl), np.flatnonzero(role == "probe"), cap(g_idx), cap(np.flatnonzero(ct)),
        cap(np.flatnonzero((role == "bad") & ~ct))]))

    tx = np.floor(xy[s_idx, 0] / TILE_M).astype(np.int64)
    ty = np.floor(xy[s_idx, 1] / TILE_M).astype(np.int64)
    order = np.lexsort((ty, tx))
    s_idx, tx, ty = s_idx[order], tx[order], ty[order]
    brk = np.flatnonzero((np.diff(tx) != 0) | (np.diff(ty) != 0)) + 1
    starts = np.r_[0, brk]
    ends = np.r_[brk, len(s_idx)]

    n = len(s_idx)
    m_gl = np.full(n, np.nan, np.float32)
    m_gg = np.full(n, np.nan, np.float32)
    m_b = np.full(n, np.nan, np.float32)
    n_loc = np.zeros(n, np.int32)
    for a, e in zip(starts, ends):
        q = s_idx[a:e]
        c = np.array([(tx[a] + 0.5) * TILE_M, (ty[a] + 0.5) * TILE_M])
        Zq = Z[q]
        # global good + bad: full fixed pools, excluded columns knocked out
        sg = Zq @ gs_T
        ex = gs_tree.query_ball_point(c, R_EX)
        if ex:
            sg[:, ex] = -2.0
        m_gg[a:e] = topk_mean(sg, K) if len(gs) - len(ex) >= K else np.nan
        sb = Zq @ bs_T
        ex = bs_tree.query_ball_point(c, R_EX)
        if ex:
            sb[:, ex] = -2.0
        m_b[a:e] = topk_mean(sb, K) if len(bs) - len(ex) >= K else np.nan
        # local good: nearest LOCAL_N natural points in [R_EX, 50 km]
        n_in = int(g_tree.query_ball_point(c, R_EX, return_length=True))
        kk = min(len(g_idx), n_in + LOCAL_N)
        d, j = g_tree.query(c, k=kk, distance_upper_bound=MAX_LOCAL_M)
        d, j = np.atleast_1d(d), np.atleast_1d(j)
        keep = np.isfinite(d) & (d > R_EX)
        loc = g_idx[j[keep]]
        n_loc[a:e] = len(loc)
        if len(loc) >= K:
            m_gl[a:e] = topk_mean(Zq @ Z[loc].T, K)

    out = df.iloc[s_idx][["point_id", "bioregion_id", "role", "cultivated_test", "x", "y",
                          "lat", "lon", "source"]].reset_index(drop=True)
    out["m_good_local"], out["m_good_global"], out["m_bad"] = m_gl, m_gg, m_b
    out["dor_local"] = m_b / (m_gl + m_b + EPS)
    out["dor_global"] = m_b / (m_gg + m_b + EPS)
    out["n_local_pool"] = n_loc
    out["whitener"] = w_src
    return out


def main():
    t0 = time.time()
    pts = pd.read_parquet(HERE / "data" / "points.parquet")
    pts = pts[pts["role"] != "other"].reset_index(drop=True)
    unl_all = pts.loc[pts["role"] == "unlabelled", EMB].to_numpy(np.float32)
    w_nat = fit_whitener(unl_all, seed=SEED)

    frames = []
    for b, df in pts.groupby("bioregion_id", sort=True):
        t = time.time()
        # Own generator per bioregion: its reference subsample must not depend on how
        # many bioregions were scored before it (e.g. after a restart or a filter).
        sc = score_bioregion(df.reset_index(drop=True), w_nat,
                             np.random.default_rng((SEED, int(b))))
        if sc.empty:
            print(f"bio {b:>3}: skipped (too few references)")
            continue
        frames.append(sc)
        print(f"bio {b:>3}: {len(sc):>7,} scored "
              f"({int((sc.role == 'unlabelled').sum()):,} abandoned) in {time.time() - t:5.1f}s")
    s = pd.concat(frames, ignore_index=True)

    # 50 km grid cells: only for 03_summarise.py's resampling of abandoned shares
    s["block"] = (np.floor(s["x"] / BLOCK_M).astype(int).astype(str) + "_"
                  + np.floor(s["y"] / BLOCK_M).astype(int).astype(str))
    lab = np.where(s["role"] == "good", "good", np.where(s["cultivated_test"], "bad", "none"))
    s["label"] = lab

    # knndm folds per bioregion, shared by both scopes: labelled points are the
    # training set, abandoned points the prediction set the folds imitate.
    s["cv_fold"] = pd.Series(pd.NA, index=s.index, dtype="Int64")
    fold_info: dict[str, dict] = {}
    for b, d in s.groupby("bioregion_id"):
        is_lab = (d["label"] != "none").to_numpy()
        is_ab = (d["role"] == "unlabelled").to_numpy()
        if is_lab.sum() < KNNDM_K or not is_ab.any():
            fold_info[str(b)] = {"status": "no folds",
                                 "n_labelled": int(is_lab.sum()), "n_abandoned": int(is_ab.sum())}
            continue
        t = time.time()
        res = knndm_folds(d.loc[is_lab, ["x", "y"]].to_numpy(),
                          d.loc[is_ab, ["x", "y"]].to_numpy(), seed=SEED)
        s.loc[d.index[is_lab], "cv_fold"] = res.fold
        fold_info[str(b)] = res.summary()
        print(f"bio {b:>3}: knndm W={res.W:.0f} q={res.q} ({res.clustering}, "
              f"{res.n_train:,} labelled) in {time.time() - t:4.1f}s")

    thr = {}
    for scope in ("local", "global"):
        col = f"dor_{scope}"
        s[f"threshold_{scope}"] = np.nan
        for b, d in s.groupby("bioregion_id"):
            lb = d["label"]
            fin = d[col].notna()
            n_g, n_b = int(((lb == "good") & fin).sum()), int(((lb == "bad") & fin).sum())
            if n_g < 30 or n_b < 30 or d[col].notna().sum() < 60 or d["cv_fold"].isna().all():
                thr.setdefault(str(b), {})[scope] = {"status": "too_few_labels",
                                                     "n_good": n_g, "n_bad": n_b}
                continue
            fit = calibrate_threshold_blocked(d[col], lb, d["cv_fold"])
            # labelled points: their out-of-fold fit (NaN where abstained);
            # everything else, in no fold: the fit on all labels
            s.loc[d.index, f"threshold_{scope}"] = threshold_for_folds(d["cv_fold"], fit)
            fit = {**fit, "n_folds_abstained": len(fit["abstained"]),
                   "knndm": fold_info.get(str(b))}
            thr.setdefault(str(b), {})[scope] = fit
        dc = s[col].to_numpy()
        tc = s[f"threshold_{scope}"].to_numpy()
        s[f"condition_{scope}"] = np.where(
            ~np.isfinite(dc) | ~np.isfinite(tc), "no_data",
            np.where(dc >= tc, "good_condition", "poor_condition"))

    # Natural percentile: share of the bioregion's scored natural points with DoR <= this one.
    for scope in ("local", "global"):
        col = f"dor_{scope}"
        s[f"nat_pctl_{scope}"] = np.nan
        for b, d in s.groupby("bioregion_id"):
            ref = np.sort(d.loc[d["role"] == "good", col].dropna().to_numpy())
            if len(ref) < 30:
                continue
            v = d[col].to_numpy()
            pct = 100.0 * np.searchsorted(ref, v, side="right") / len(ref)
            s.loc[d.index, f"nat_pctl_{scope}"] = np.where(np.isfinite(v), pct, np.nan)

    out = HERE / "data"
    s.drop(columns=["label"]).to_parquet(out / "scores.parquet", index=False)
    (out / "thresholds.json").write_text(json.dumps(thr, indent=1, default=float))
    print(f"wrote scores.parquet ({len(s):,} rows) + thresholds.json in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
