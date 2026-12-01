"""Decision checks in more bioregions: do the 3 km exclusion and embedding-based reference neighbours hold up elsewhere?

Deployed models (scorer.build, 2022), national sample, four bioregions from four biomes plus bioregion 20 (the
thicket, where the plot-based checks of sensitivity/thicket_plot_checks.py were run):
  10 Dry Highveld Grassland, 6 Central Bushveld (Savanna), 70 Southwest Fynbos, 64 Upper Karoo (Nama-Karoo), 20.

A. 3 km exclusion: correlogram of the deployed DoR (3 km exclusion, all three contrast pools) among stable
   reference points and among old-field sample points: Moran-type correlation of standardised DoR per distance bin
   (pair sampling and bins as sensitivity/spatial_autocorrelation.py).
B. Embedding vs geographic reference neighbours (outside the thicket, where no condition labels exist):
   converted-land DoR m_conv / (m_ref + m_conv) with
     emb   : the k embedding-nearest references of the whole bioregion beyond 3 km (deployed choice)
     geo   : the k ground-nearest references beyond 3 km (no embedding selection)
     geo500_emb35 : the 35 embedding-nearest among the 500 ground-nearest references beyond 3 km
   (the same rule for the reference and the converted pool; k = scorer.K for every arm). Each arm is scored both as
   the converted-land sub-score ("conv") and as the deployed DoR ("full": the deployed combination of the available
   sub-scores, with the same neighbour rule applied to the reference and every contrast pool). For each arm: AUC
   stable references vs cropland (self-scored, 3 km exclusion), Youden threshold, and the share of old-field sample
   points above it. The circularity concern predicts that embedding neighbours make old fields look better than
   geographic ones. Setter shares: sensitivity/lowest_contrast_pool.py.

Inputs: data/points/national_points_v3.parquet, data/points/niaps_national_v3.parquet,
        results/oldfield_scores/ (via numbers/headline_numbers.py)
Outputs: results/decision_checks.json
Run: pixi run python workflow/sensitivity/decision_checks.py
"""
import json

import numpy as np
from scipy.spatial import cKDTree

import paths
import scorer
import shared

BIOS = [10, 6, 70, 64, 20]
sa = paths.load_script("sensitivity/spatial_autocorrelation.py", "sa")
hs = paths.load_script("numbers/headline_numbers.py", "hs")


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def geo_m(Zq, xq, pool, k=scorer.K, n=None):
    """Mean cosine distance to the k embedding-nearest among the n ground-nearest refs beyond 3 km (n = k: the k
    ground-nearest)."""
    Zr, xr, tr = pool
    n = n or k
    out = np.full(len(Zq), np.nan, np.float32)
    dd, ii = tr.query(xq, min(n + 600, len(xr)))
    for i in range(len(Zq)):
        ok = np.isfinite(dd[i]) & (dd[i] > scorer.EXCL)
        c = ii[i][ok][:n]
        if len(c) < k:
            continue
        d = 1.0 - Zr[c] @ Zq[i]
        out[i] = np.sort(d)[:k].mean()
    return out


def main():
    N = scorer.national(2022)
    rng = np.random.default_rng(shared.SEED)
    res = {"bins_km": sa.LAB, "bioregions": {}}
    for b in BIOS:
        m = scorer.build(N, b, 2022)
        if isinstance(m, str):
            res["bioregions"][b] = {"skip": m}
            continue
        df = N[N.bioregion_id == b].reset_index(drop=True)
        role = df.role.to_numpy()
        crop = df.cultivated_test.to_numpy().astype(bool) & (role == "bad")
        iav = df.iav.to_numpy(float)
        st = (role == "good") & (iav <= np.nanquantile(iav[crop], scorer.CUT)) & scorer.ref_rule(df)
        ab = role == "unlabelled"
        X, xy = df[shared.EMB].to_numpy(np.float32), df[["x", "y"]].to_numpy(float)
        Z = m.whiten(X)
        o = {"n_reference": int(st.sum()), "n_cropland": int(crop.sum()), "n_oldfield_points": int(ab.sum())}
        # A. correlogram of the deployed DoR
        for name, sel in (("dor_corr_references", st), ("dor_corr_oldfield_points", ab)):
            idx = np.flatnonzero(sel)
            if len(idx) > 4000:
                idx = rng.choice(idx, 4000, replace=False)
            v = scorer.score(m, Z[idx], xy[idx], whitened=True).astype(float)
            ok = np.isfinite(v)
            idx, v = idx[ok], v[ok]
            z = (v - v.mean()) / v.std()
            ia, ib, dd = sa.pair_sample(xy[idx], xy[idx], rng, True)
            o[name] = sa.by_bin(dd, z[ia] * z[ib])
        # B. embedding vs geographic neighbours, converted-land DoR
        G = m.pools["good"]
        CT = [t for t in scorer.TERMS if t in m.pools]
        arms = {}
        qs = {}
        for name, sel in (("ref", st), ("crop", crop), ("old", ab)):
            q = np.flatnonzero(sel)
            qs[name] = rng.choice(q, 3000, replace=False) if len(q) > 3000 else q
        for arm in ("emb", "geo", "geo500_emb35"):
            def f(q, pool, arm=arm):
                if arm == "emb":
                    return scorer.knn_mean(Z[q], xy[q], pool)
                return geo_m(Z[q], xy[q], pool, n=500 if arm == "geo500_emb35" else None)
            sc = {"conv": {}, "full": {}}
            for name, q in qs.items():
                mg = f(q, G)
                subs = {t: f(q, m.pools[t]) for t in CT}
                sc["conv"][name] = subs["conv"] / (mg + subs["conv"] + shared.EPS)
                sc["full"][name] = scorer.combine({t: v / (mg + v + shared.EPS) for t, v in subs.items()})
            for kind, s_ in sc.items():
                y = np.r_[np.ones(len(s_["ref"]), bool), np.zeros(len(s_["crop"]), bool)]
                thr = hs.youden(np.r_[s_["ref"], s_["crop"]], y)
                arms[f"{arm}_{kind}"] = {"auc_ref_vs_cropland": round(auc(s_["ref"], s_["crop"]), 4),
                                         "threshold": round(float(thr), 4),
                                         "oldfield_share_above_threshold": round(float(np.nanmean(s_["old"] > thr)), 4),
                                         "oldfield_median_dor": round(float(np.nanmedian(s_["old"])), 4),
                                         "ref_median_dor": round(float(np.nanmedian(s_["ref"])), 4),
                                         "crop_median_dor": round(float(np.nanmedian(s_["crop"])), 4)}
        o["neighbours"] = arms
        res["bioregions"][b] = o
        print(b, json.dumps({k: v for k, v in o.items() if not k.startswith("dor_corr")}), flush=True)
        for name in ("dor_corr_references", "dor_corr_oldfield_points"):
            print("  ", name, " ".join(f"{lab}:{o[name][lab]['mean']}" for lab in sa.LAB[:13]), flush=True)
    (paths.RESULTS / "decision_checks.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
