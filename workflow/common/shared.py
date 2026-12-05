"""Shared helpers: embeddings, whitening, k-NN distances, scorers on a reference line, metrics and data loading.

The `Data` class loads the expert-labelled plots (classes intact / moderate / severe) and the national point
sample of one bioregion (default: Albany Thicket, bioregion 20): near-natural points (role good) and
converted-land points (role bad: cropland and built-up). Embeddings are whitened (shrunk covariance, cosine
space) with a whitener fitted without labels on the near-natural and abandoned points. Folds are geographic
(kNNDM), matched to the national points. Any national reference within EXCL_M (3 km) of a probe is removed from
every pool that probe is scored against.

Scorers of a probe against a good (near-natural) and a bad (contrast) pool:
  dor     m_bad / (m_good + m_bad), m = mean cosine distance to the k nearest references
  mbad    m_bad alone (distance from the bad pool)
  axis    position on the line between the two pool centroids (unit-normalised centroids, unit direction),
          median-anchored: 0 = median bad reference, 1 = median good reference, unclipped
  lda     as axis, but the direction is Fisher's: shrunk within-pool covariance inverse times the
          centroid difference
Metrics: class-pair AUCs, Cohen's d, Spearman rank correlation, out-of-fold balanced accuracy of a 3-class map.

Inputs: data/points/points.parquet, data/points/niaps.parquet (optional).
Outputs: none (helpers only).
Imported by workflow/common/scorer.py, workflow/common/pools.py and the evaluation, tuning and sensitivity scripts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import paths  # noqa: E402,F401  (puts the condition package on sys.path)
from condition.whiten import fit_whitener  # noqa: E402

EMB = [f"A{i:02d}" for i in range(64)]
MEMB = [f"M{i:02d}" for i in range(64)]
K = 25
EXCL_M = 3_000.0
LOCAL_N = 1_920
LOCAL_MAX_M = 50_000.0
EPS = 1e-12
SEED = 42
CLS = ["intact", "moderate", "severe"]
ORD = {"severe": 0, "moderate": 1, "intact": 2}


def unit(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + EPS)


# --------------------------------------------------------------------------- data
class Data:
    """Plots, national near-natural / converted points, whitened embeddings, folds."""

    def __init__(self, emb: str = "2022", bioregion: int | None = 20, seed: int = SEED):
        P = pd.read_parquet(paths.POINTS / "points.parquet")
        cols = EMB if emb == "2022" else MEMB
        P = P[P[cols].notna().all(axis=1)].reset_index(drop=True)
        nat = P["set"] == "national"
        if bioregion is not None:
            P = P[~nat | (P["bioregion_id"] == bioregion)].reset_index(drop=True)
            nat = P["set"] == "national"
        flags = paths.POINTS / "niaps.parquet"
        if flags.exists():
            P = P.merge(pd.read_parquet(flags)[["pid", "niaps", "niaps_frac3"]], on="pid", how="left")
        self.P = P
        self.plots = P[P["set"] == "plot"].reset_index(drop=True)
        self.good = P[nat & (P["role"] == "good")].reset_index(drop=True)
        self.bad = P[nat & (P["role"] == "bad")].reset_index(drop=True)
        dom = P[nat & P["role"].isin(["good", "unlabelled"])]
        # label-free metric: fitted on the domain's natural + abandoned points
        self.W = fit_whitener(dom[cols].to_numpy(np.float32), seed=seed)
        self.Zp = self.W(self.plots[cols].to_numpy(np.float32))
        self.Zg = self.W(self.good[cols].to_numpy(np.float32))
        self.Zb = self.W(self.bad[cols].to_numpy(np.float32))
        self.xy_p = self.plots[["x", "y"]].to_numpy()
        self.xy_g = self.good[["x", "y"]].to_numpy()
        self.xy_b = self.bad[["x", "y"]].to_numpy()
        self.tg, self.tb = cKDTree(self.xy_g), cKDTree(self.xy_b)
        self.cls = self.plots["cls"].to_numpy()
        self.efg = self.plots["efg"].fillna("NA").to_numpy()
        # converted-land probes: a fixed sample of cropland points, scored like plots
        rng = np.random.default_rng(seed)
        ct = np.flatnonzero(self.bad["cultivated_test"].to_numpy().astype(bool))
        self.conv_probe = np.sort(rng.choice(ct, min(1500, len(ct)), replace=False))
        self.emb = emb

    def folds(self, k: int = 10, seed: int = SEED):
        """Geographic knndm folds of the plots, matched to the national domain."""
        from condition.folds import knndm_folds
        dom = self.P[(self.P["set"] == "national") & self.P["role"].isin(["good", "unlabelled"])]
        pred = dom[["x", "y"]].to_numpy()
        if len(pred) > 10_000:
            pred = pred[np.random.default_rng(seed).choice(len(pred), 10_000, replace=False)]
        fr = knndm_folds(self.xy_p, pred, k=k, seed=seed)
        return fr

    # probes: plots then the converted sample
    def probes(self):
        Zq = np.vstack([self.Zp, self.Zb[self.conv_probe]])
        xy = np.vstack([self.xy_p, self.xy_b[self.conv_probe]])
        return Zq, xy


# --------------------------------------------------------------------------- scorers
def topk_mean_dist(S: np.ndarray, k: int = K) -> np.ndarray:
    """S: (n, m) cosine similarities with excluded columns at -2."""
    if S.shape[1] < k:
        return np.full(S.shape[0], np.nan, np.float32)
    top = -np.partition(-S, k - 1, axis=1)[:, :k]
    out = (1.0 - top).mean(axis=1)
    out[(top <= -1.5).any(axis=1)] = np.nan          # fewer than k valid columns
    return out.astype(np.float32)


def excl_lists(tree: cKDTree, xy: np.ndarray, r: float = EXCL_M):
    return tree.query_ball_point(xy, r)


def knn_global(Zq, Zr, ex_lists, k=K, chunk=512):
    """Mean distance to the k nearest refs of a global pool, per-probe exclusion."""
    out = np.empty(len(Zq), np.float32)
    ZrT = np.ascontiguousarray(Zr.T)
    for a in range(0, len(Zq), chunk):
        S = Zq[a:a + chunk] @ ZrT
        for i, ex in enumerate(ex_lists[a:a + chunk]):
            if ex:
                S[i, ex] = -2.0
        out[a:a + chunk] = topk_mean_dist(S, k)
    return out


def remap_excl(ex_lists, keep_idx: np.ndarray, n_full: int):
    """Exclusion lists in full-pool indices -> indices into pool[keep_idx]."""
    pos = np.full(n_full, -1, np.int64)
    pos[keep_idx] = np.arange(len(keep_idx))
    out = []
    for ex in ex_lists:
        if ex:
            p = pos[np.asarray(ex)]
            out.append(p[p >= 0].tolist())
        else:
            out.append([])
    return out


MIN_POOL = 5           # fewer refs than this in either pool -> abstain
MIN_GAP = 1e-6         # anchors closer than this (or inverted) -> abstain


def _direction(mg, mb, scat, n, kind, shrink):
    """Unit direction from the bad pool to the good pool.

    axis: difference of the unit-normalised centroids.
    lda : Fisher -- shrunk pooled within-pool covariance inverse times the
          centroid difference (`scat` = summed within-pool scatter, `n` = n_g + n_b).
    """
    if kind == "axis":
        return unit(unit(mg) - unit(mb))
    Sw = scat / max(n - 2, 1)
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0])
    return unit(np.linalg.solve(Sw, mg - mb))


def axis_fit(G: np.ndarray, B: np.ndarray, kind: str = "axis", shrink: float = 0.2):
    """(w, a_g, a_b): direction and median anchors; w is None when degenerate."""
    if len(G) < MIN_POOL or len(B) < MIN_POOL:
        return None, np.nan, np.nan
    G, B = np.asarray(G, np.float64), np.asarray(B, np.float64)
    mg, mb = G.mean(0), B.mean(0)
    scat = None
    if kind == "lda":
        Gc, Bc = G - mg, B - mb
        scat = Gc.T @ Gc + Bc.T @ Bc
    elif kind != "axis":
        raise ValueError(kind)
    w = _direction(mg, mb, scat, len(G) + len(B), kind, shrink)
    a_g, a_b = float(np.median(G @ w)), float(np.median(B @ w))
    if not a_g - a_b > MIN_GAP:
        return None, np.nan, np.nan
    return w.astype(np.float32), a_g, a_b


def axis_score(Zq, G, B, kind="axis"):
    """0 = median bad ref, 1 = median good ref, unclipped; NaN if degenerate."""
    w, a_g, a_b = axis_fit(G, B, kind)
    if w is None:
        return np.full(len(Zq), np.nan, np.float32)
    return ((Zq @ w - a_b) / (a_g - a_b)).astype(np.float32)


def axis_global(Zq, G, B, exg, exb, kind="axis", shrink: float = 0.2):
    """Line score with a per-probe exclusion applied to EVERY fitted component:
    the pool means, the LDA scatter and the median anchors are all computed
    without the excluded rows (sums / scatter matrices are downdated, the
    anchors are medians of the masked projections)."""
    G64, B64 = np.asarray(G, np.float64), np.asarray(B, np.float64)
    sg, sb = G64.sum(0), B64.sum(0)
    if kind == "lda":
        SG, SB = G64.T @ G64, B64.T @ B64
    out = np.full(len(Zq), np.nan, np.float32)
    w0, a_g0, a_b0 = axis_fit(G, B, kind, shrink)
    mask_g = np.ones(len(G), bool)
    mask_b = np.ones(len(B), bool)
    for i in range(len(Zq)):
        eg, eb = exg[i], exb[i]
        if not eg and not eb:
            if w0 is not None:
                out[i] = (Zq[i] @ w0 - a_b0) / (a_g0 - a_b0)
            continue
        ng, nb = len(G) - len(eg), len(B) - len(eb)
        if ng < MIN_POOL or nb < MIN_POOL:
            continue
        Xg, Xb = G64[eg], B64[eb]
        mg = (sg - Xg.sum(0)) / ng
        mb = (sb - Xb.sum(0)) / nb
        scat = None
        if kind == "lda":
            scat = (SG - Xg.T @ Xg - ng * np.outer(mg, mg)) + (SB - Xb.T @ Xb - nb * np.outer(mb, mb))
        w = _direction(mg, mb, scat, ng + nb, kind, shrink)
        mask_g[eg] = False
        mask_b[eb] = False
        a_g, a_b = float(np.median((G64 @ w)[mask_g])), float(np.median((B64 @ w)[mask_b]))
        mask_g[eg] = True
        mask_b[eb] = True
        if a_g - a_b > MIN_GAP:
            out[i] = (Zq[i] @ w - a_b) / (a_g - a_b)
    return out


# --------------------------------------------------------------------------- metrics
def _auc(y, s):
    m = np.isfinite(s)
    y, s = y[m], s[m]
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    return float(roc_auc_score(y, s))


def cohen_d(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (sp + EPS))


def metrics(cls: np.ndarray, s: np.ndarray, s_conv: np.ndarray | None = None) -> dict:
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    r = {"n": int(ok.sum())}
    r["auc_is"] = _auc(cls[np.isin(cls, ["intact", "severe"])] == "intact",
                       s[np.isin(cls, ["intact", "severe"])])
    r["auc_im"] = _auc(cls[np.isin(cls, ["intact", "moderate"])] == "intact",
                       s[np.isin(cls, ["intact", "moderate"])])
    r["auc_ms"] = _auc(cls[np.isin(cls, ["moderate", "severe"])] == "moderate",
                       s[np.isin(cls, ["moderate", "severe"])])
    r["auc_irest"] = _auc(cls == "intact", s)
    o = np.array([ORD[c] for c in cls])
    r["rho3"] = float(spearmanr(s[ok], o[ok]).statistic)
    r["d_is"] = cohen_d(s[cls == "intact"], s[cls == "severe"])
    r["d_im"] = cohen_d(s[cls == "intact"], s[cls == "moderate"])
    r["d_ms"] = cohen_d(s[cls == "moderate"], s[cls == "severe"])
    for c in CLS:
        r[f"med_{c}"] = float(np.nanmedian(s[cls == c]))
    if s_conv is not None:
        sc = np.asarray(s_conv, float)
        y = np.r_[np.ones((cls == "intact").sum(), bool), np.zeros(len(sc), bool)]
        r["auc_int_vs_conv"] = _auc(y, np.r_[s[cls == "intact"], sc])
        y = np.r_[np.ones((cls == "severe").sum(), bool), np.zeros(len(sc), bool)]
        r["auc_sev_vs_conv"] = _auc(y, np.r_[s[cls == "severe"], sc])
        r["med_conv"] = float(np.nanmedian(sc))
    return r


def ordinal_bacc(cls, s, fold, n_grid=60, xy=None, buf=EXCL_M):
    """Balanced accuracy of a 3-class map from two cut points on `s`, the cut
    points fitted out of fold (grid over quantiles of the other folds). With
    `xy`, plots within `buf` of the held-out fold are left out of the fit too."""
    s = np.asarray(s, float)
    o = np.array([ORD[c] for c in cls])
    pred = np.full(len(s), -1)
    for f in np.unique(fold):
        tr = (fold != f) & np.isfinite(s)
        if xy is not None:
            dist, _ = cKDTree(xy[fold == f]).query(xy)
            tr &= dist > buf
        te = (fold == f) & np.isfinite(s)
        q = np.quantile(s[tr], np.linspace(0.02, 0.98, n_grid))
        best, cut = -1, (q[0], q[-1])
        for i in range(len(q)):
            lo = q[i]
            for hi in q[i + 1:]:
                p = np.where(s[tr] < lo, 0, np.where(s[tr] < hi, 1, 2))
                ba = np.mean([np.mean(p[o[tr] == c] == c) for c in (0, 1, 2)])
                if ba > best:
                    best, cut = ba, (lo, hi)
        pred[te] = np.where(s[te] < cut[0], 0, np.where(s[te] < cut[1], 1, 2))
    m = pred >= 0
    return float(np.mean([np.mean(pred[m & (o == c)] == c) for c in (0, 1, 2)]))


def nested_outer_table() -> pd.DataFrame:
    """Per-bioregion nested outer-fold AUCs (Fig. 7a, Table S1) as one row per bioregion and setting.

    Built from the committed results/tuning/nested_v3/fig5a_nested_outer.json, in the same layout as the
    .parquet that evaluation/nested_auc_by_bioregion.py writes next to it (which git does not keep), so that
    Table S1 and Fig. 7a do not need a rerun of stage 4."""
    import json
    js = json.loads((paths.TUNING / "nested_v3" / "fig5a_nested_outer.json").read_text(encoding="utf-8"))
    flat = []
    for tag, key in (("nested", "nested"), ("deployed", "deployed_all_data")):
        for r in js.get(key, []):
            q = {k: v for k, v in r.items() if k != "params"}
            for k in [k for k in q if k.endswith("_ci")]:
                lo, hi = q.pop(k) or (None, None)
                q[k + "_lo"], q[k + "_hi"] = lo, hi
            flat.append({"setting": tag, **q})
    return pd.DataFrame(flat)
