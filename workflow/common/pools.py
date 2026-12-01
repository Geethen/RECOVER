"""Contrast pools of the condition score: bioregion edges, adjacent-bioregion points and k-nearest-neighbour distances.

Reference (near-natural) points of other bioregions that lie well inside their own bioregion form one of the
contrast pools of the score; this module selects them. It also holds the plain k-NN distance functions
(references within 3 km of the probe are excluded) and DoR = m_contrast / (m_good + m_contrast), where m is the
mean cosine distance to the k nearest references.
  core_grid      distance (km) from each ~1 km cell to the nearest cell of another bioregion; azonal
                 units and patches < 25 km2 do not count as edges; cached
  adjacency      which bioregions share a boundary
  core_km        that distance at each point
  select_other   adjacent-bioregion near-natural points for a target bioregion (rule "D10_adj" etc.)
  topk, mk, dor  the k smallest distances, their mean, and the DoR

Inputs: data/external/bioregions_30m.tif; data/points/bioregion_core_1km.npz (cache, written on first use).
Outputs: data/points/bioregion_core_1km.npz (cache only).
Imported by workflow/common/scorer.py and by the cross-validation and tuning scripts.
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage
from scipy.spatial import cKDTree

import paths
import shared
from shared import K, EXCL_M

RASTER = paths.EXTERNAL / "bioregions_30m.tif"

CORE_CACHE = paths.POINTS / "bioregion_core_1km.npz"

FACTOR = 33                    # 30 m -> ~1 km

AZONAL = [13, 17, 23, 28, 32]  # zonal & intrazonal forests, azonal forests, alluvial, inland saline, seashore

MIN_PATCH = 25                 # cells (~25 km2)

PROBE_CAP = 6_000

MIN_LAB, MIN_ABAND = 40, 20

# --------------------------------------------------------------------------- cores
def core_grid():
    """Per bioregion: distance (km) from each ~1 km cell to the nearest cell of a
    DIFFERENT bioregion (no-data / outside SA does not count as a boundary)."""
    if CORE_CACHE.exists():
        z = np.load(CORE_CACHE)
        return z["R"], z["D"], z["ids"], tuple(z["tf"])
    with rasterio.open(RASTER) as s:
        h, w = s.height // FACTOR, s.width // FACTOR
        R = s.read(1, out_shape=(h, w), resampling=Resampling.mode)
        tf = s.transform * s.transform.scale(s.width / w, s.height / h)
    px_km = abs(tf.a) / 1000
    ids = np.array([i for i in np.unique(R) if i != 0])
    # boundaries are with ZONAL neighbours only: azonal units (forests, alluvial,
    # inland saline, seashore) are strips and inclusions inside every bioregion,
    # and so are patches of any unit under MIN_PATCH km2; neither counts as an edge
    Rz = np.where(np.isin(R, AZONAL), 0, R)
    for b in ids:
        lab, n = ndimage.label(Rz == b)
        if n:
            small = np.flatnonzero(np.bincount(lab.ravel())[1:] < MIN_PATCH) + 1
            Rz[np.isin(lab, small)] = 0
    D = np.zeros((len(ids), h, w), np.float32)
    for j, b in enumerate(ids):
        other = (Rz != b) & (Rz != 0)
        D[j] = ndimage.distance_transform_edt(~other) * px_km
    tfa = (tf.a, tf.b, tf.c, tf.d, tf.e, tf.f)
    np.savez_compressed(CORE_CACHE, R=R, D=D, ids=ids, tf=np.array(tfa))
    return R, D, ids, tfa

def adjacency(R, ids):
    adj = {int(b): set() for b in ids}
    for a, b in ((R[:, :-1], R[:, 1:]), (R[:-1, :], R[1:, :])):
        m = (a != b) & (a != 0) & (b != 0)
        for x, y in set(zip(a[m].tolist(), b[m].tolist())):
            adj[x].add(y)
            adj[y].add(x)
    return adj

def core_km(df, R, D, ids, tf):
    """Distance from each point to the nearest cell of another bioregion than its own."""
    a, _, c, _, e, f = tf
    col = np.clip(((df["x"].to_numpy() - c) / a).astype(int), 0, R.shape[1] - 1)
    row = np.clip(((df["y"].to_numpy() - f) / e).astype(int), 0, R.shape[0] - 1)
    pos = {int(b): j for j, b in enumerate(ids)}
    j = np.array([pos.get(int(b), -1) for b in df["bioregion_id"].to_numpy()])
    out = np.full(len(df), np.nan, np.float32)
    ok = j >= 0
    out[ok] = D[j[ok], row[ok], col[ok]]
    return out

# --------------------------------------------------------------------------- kNN parts
def topk(Zq, xyq, Zr, xyr, k=K, chunk=512):
    """Sorted k smallest cosine distances per probe (references within 3 km excluded);
    padded with inf when there are fewer than k valid references."""
    out = np.full((len(Zq), k), np.inf, np.float32)
    if len(Zr) == 0:
        return out
    ex = cKDTree(xyr).query_ball_point(xyq, EXCL_M)
    ZrT = np.ascontiguousarray(Zr.T)
    kk = min(k, len(Zr))
    for s in range(0, len(Zq), chunk):
        S = Zq[s:s + chunk] @ ZrT
        for i, e in enumerate(ex[s:s + chunk]):
            if e:
                S[i, e] = -2.0
        top = -np.partition(-S, kk - 1, axis=1)[:, :kk]
        dd = np.sort(1.0 - top, axis=1)
        dd[dd >= 2.5] = np.inf
        out[s:s + chunk, :kk] = dd
    return out

def mk(*parts):
    """Mean of the k smallest distances over the union of pools."""
    d = np.sort(np.hstack(parts), axis=1)[:, :K]
    m = d.mean(axis=1)
    m[~np.isfinite(m)] = np.nan
    return m

def dor(mg, mb):
    return mb / (mg + mb + shared.EPS)

# --------------------------------------------------------------------------- selections
SPECS = {
    # name: (depth_km, which, cap, hard, mode)
    "D0_all":        (0, "all", 2000, None, "pool"),
    "D5_all":        (5, "all", 2000, None, "pool"),
    "D10_all":       (10, "all", 2000, None, "pool"),
    "D20_all":       (20, "all", 2000, None, "pool"),
    "D40_all":       (40, "all", 2000, None, "pool"),
    "D0_adj":        (0, "adj", 2000, None, "pool"),
    "D10_adj":       (10, "adj", 2000, None, "pool"),
    "D20_adj":       (20, "adj", 2000, None, "pool"),
    "D10_sim3":      (10, "sim3", 2000, None, "pool"),
    "D20_sim3":      (20, "sim3", 2000, None, "pool"),
    "D10_nonadj":    (10, "nonadj", 2000, None, "pool"),
    "D20_nonadj":    (20, "nonadj", 2000, None, "pool"),
    "D10_all_n500":  (10, "all", 500, None, "pool"),
    "D10_all_n5000": (10, "all", 5000, None, "pool"),
    "D10_all_hard":  (10, "all", 2000, "hard", "pool"),
    "D10_all_easy":  (10, "all", 2000, "easy", "pool"),
    "D10_adj_easy":  (10, "adj", 2000, "easy", "pool"),
    "D20_nonadj_easy": (20, "nonadj", 2000, "easy", "pool"),
    "D0_all_min":    (0, "all", 2000, None, "min"),
    "D10_all_min":   (10, "all", 2000, None, "min"),
    "D10_adj_min":   (10, "adj", 2000, None, "min"),
    "D20_sim3_min":  (20, "sim3", 2000, None, "min"),
    "D10_adj_hard_min": (10, "adj", 2000, "hard", "min"),
}

def select_other(target, Zt_nat, oth, Zo, adj, rng):
    """Indices into `oth` (near-natural points of other bioregions) for every spec in SPECS, for the target
    bioregion `target`. Zt_nat: whitened near-natural points of the target; adj: adjacency from `adjacency`."""
    bid = oth["bioregion_id"].to_numpy().astype(int)
    cz = shared.unit(Zt_nat.mean(0))
    sim_pt = Zo @ cz
    cents = {b: shared.unit(Zo[bid == b].mean(0)) @ cz for b in np.unique(bid) if (bid == b).sum() >= 20}
    sim3 = set(sorted(cents, key=cents.get, reverse=True)[:3])
    nb = adj.get(int(target), set())
    sets = {"all": np.ones(len(oth), bool), "adj": np.isin(bid, list(nb)),
            "sim3": np.isin(bid, list(sim3)), "nonadj": ~np.isin(bid, list(nb))}
    ck = oth["core_km"].to_numpy()
    out, info = {}, {}
    for name, (dep, which, cap, hard, _) in SPECS.items():
        idx = np.flatnonzero(sets[which] & (ck >= dep))
        if hard is not None and len(idx) >= 2:
            med = np.median(sim_pt[idx])
            idx = idx[sim_pt[idx] >= med] if hard == "hard" else idx[sim_pt[idx] < med]
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        out[name] = idx
        info[name] = {"n": int(len(idx)), "bioregions": sorted(np.unique(bid[idx]).tolist())}
    info["_adjacent"] = sorted(int(b) for b in nb)
    info["_sim3"] = sorted(int(b) for b in sim3)
    return out, info

def wauc(y, s, w):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    if y[ok].sum() < 5 or (~y[ok]).sum() < 5:
        return np.nan
    return float(roc_auc_score(y[ok], s[ok], sample_weight=w[ok]))
