"""Spatial autocorrelation behind the 3 km exclusion.

Bioregion 20, 2022 embedding, whitener fitted as in the deployed method (shared.Data; same set-up as
sensitivity/exclusion_radius.py). Three views by separation distance (bins up to 50 km):
  1. Correlogram of the whitened embedding: mean cosine similarity of point pairs (untransformed-untransformed,
     cropland-cropland, untransformed-cropland), relative to its value at 25-50 km.
  2. Neighbour enrichment: with NO exclusion, where (in km) the k = 25 embedding-nearest references of each
     probe lie, divided by where a random reference of the same pool lies. > 1 = neighbours over-drawn from
     that distance band (the contamination the exclusion removes).
  3. Correlogram of the DoR itself (stable pools, 3 km exclusion) among the self-scored stable untransformed points
     and the training plots: Moran-type correlation of pairs per distance bin.
Its pair_sample / by_bin helpers are reused by sensitivity/decision_checks.py and sensitivity/thicket_plot_checks.py.

Inputs: data/points/points.parquet, data/points/niaps.parquet (via shared.Data)
Outputs: results/spatial_autocorr.json
Run: pixi run python workflow/sensitivity/spatial_autocorrelation.py
"""
import json

import numpy as np
from scipy.spatial import cKDTree

import paths
import shared

EDGES = np.array([0, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 25000,
                  50000], float)
LAB = [f"{a / 1000:g}-{b / 1000:g}" for a, b in zip(EDGES[:-1], EDGES[1:])]
NPAIR = 400_000


def pair_sample(xa, xb, rng, same):
    """Pairs stratified by distance: all close pairs (<= 5 km, subsampled) + random pairs for the far bins."""
    ia, ib = [], []
    t = cKDTree(xb)
    for i, nb in enumerate(t.query_ball_point(xa, 5000.0)):
        nb = np.asarray(nb, int)
        if same:
            nb = nb[nb > i]
        if len(nb) > 60:
            nb = rng.choice(nb, 60, replace=False)
        ia.append(np.full(len(nb), i)); ib.append(nb)
    ra, rb = rng.integers(0, len(xa), NPAIR), rng.integers(0, len(xb), NPAIR)
    keep = ra != rb if same else np.ones(NPAIR, bool)
    ia = np.r_[np.concatenate(ia), ra[keep]]; ib = np.r_[np.concatenate(ib), rb[keep]]
    return ia, ib, np.hypot(*(xa[ia] - xb[ib]).T)


def by_bin(d, v):
    b = np.digitize(d, EDGES) - 1
    out = {}
    for j, lab in enumerate(LAB):
        m = b == j
        out[lab] = {"mean": round(float(np.mean(v[m])), 4) if m.sum() >= 30 else None, "n": int(m.sum())}
    return out


def correlogram(Za, xa, Zb, xb, rng, same):
    ia, ib, d = pair_sample(xa, xb, rng, same)
    sim = np.einsum("ij,ij->i", Za[ia], Zb[ib])
    r = by_bin(d, sim)
    base = r[LAB[-1]]["mean"]
    for v in r.values():
        v["excess_over_25_50km"] = None if v["mean"] is None else round(v["mean"] - base, 4)
    return r


def enrichment(Zq, xq, R, xr, k=shared.K, chunk=512):
    """Distance distribution of the k embedding-nearest refs (no exclusion, self dropped if d == 0 and identical)
    over the distance distribution of all refs, per bin."""
    nn_d = []
    for a in range(0, len(Zq), chunk):
        S = Zq[a:a + chunk] @ R.T
        idx = np.argpartition(-S, k, axis=1)[:, :k + 1]
        for i, row in enumerate(idx):
            row = row[np.argsort(-S[i, row])]
            dd = np.hypot(*(xr[row] - xq[a + i]).T)
            row = row[dd > 0][:k]           # drop the probe itself
            nn_d.append(np.hypot(*(xr[row] - xq[a + i]).T))
    nn_d = np.concatenate(nn_d)
    rng = np.random.default_rng(shared.SEED)
    qi, ri = rng.integers(0, len(xq), 2_000_000), rng.integers(0, len(xr), 2_000_000)
    all_d = np.hypot(*(xq[qi] - xr[ri]).T)
    all_d = all_d[all_d > 0]
    p_nn = np.histogram(nn_d, EDGES)[0] / len(nn_d)
    p_all = np.histogram(all_d, EDGES)[0] / len(all_d)
    return {lab: {"share_of_knn": round(float(a), 5), "share_random": round(float(b), 5),
                  "enrichment": round(float(a / b), 2) if b > 0 else None} for lab, a, b in zip(LAB, p_nn, p_all)}


def main():
    d = shared.Data()
    rng = np.random.default_rng(shared.SEED)
    st = -d.good["iav"].to_numpy()
    hi = np.flatnonzero(st >= np.quantile(st, 0.75))
    lo = np.flatnonzero(st <= np.quantile(st, 0.10))
    crop = d.conv_probe
    res = {"bins_km": LAB}

    # 1. embedding correlogram
    gi = rng.choice(len(d.Zg), min(8000, len(d.Zg)), replace=False)
    res["emb_corr_natural"] = correlogram(d.Zg[gi], d.xy_g[gi], d.Zg[gi], d.xy_g[gi], rng, True)
    res["emb_corr_cropland"] = correlogram(d.Zb, d.xy_b, d.Zb, d.xy_b, rng, True)
    res["emb_corr_nat_x_crop"] = correlogram(d.Zg[gi], d.xy_g[gi], d.Zb, d.xy_b, rng, False)

    # 2. neighbour enrichment (no exclusion)
    G, xg = d.Zg[np.setdiff1d(hi, lo)], d.xy_g[np.setdiff1d(hi, lo)]
    B, xb = np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]])
    sg = rng.choice(len(G), 2000, replace=False)
    res["enrich_stable_in_good"] = enrichment(G[sg], xg[sg], G, xg)
    res["enrich_crop_in_bad"] = enrichment(d.Zb[crop], d.xy_b[crop], B, xb)
    res["enrich_plots_in_good"] = enrichment(d.Zp, d.xy_p, G, xg)
    res["enrich_plots_in_bad"] = enrichment(d.Zp, d.xy_p, B, xb)

    # 3. DoR correlogram (3 km exclusion, stable pools)
    def dor(Zq, xq):
        mg = shared.knn_global(Zq, G, cKDTree(xg).query_ball_point(xq, shared.EXCL_M))
        mb = shared.knn_global(Zq, B, cKDTree(xb).query_ball_point(xq, shared.EXCL_M))
        return mb / (mg + mb + shared.EPS)
    for name, Zq, xq in (("dor_corr_stable_naturals", G[sg], xg[sg]), ("dor_corr_plots", d.Zp, d.xy_p)):
        v = dor(Zq, xq)
        z = (v - v.mean()) / v.std()
        ia, ib, dd = pair_sample(xq, xq, rng, True)
        res[name] = by_bin(dd, z[ia] * z[ib])

    (paths.RESULTS / "spatial_autocorr.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k == "bins_km":
            continue
        key = "enrichment" if k.startswith("enrich") else ("excess_over_25_50km" if k.startswith("emb") else "mean")
        print(f"{k:26s} " + " ".join(f"{lab}:{v[lab][key]}" for lab in LAB))


if __name__ == "__main__":
    main()
