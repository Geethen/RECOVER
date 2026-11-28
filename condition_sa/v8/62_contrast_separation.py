"""Out-of-fold separation of the reference from EACH contrast pool (user doc comment, 2026-10-25).

25_deploy_all_bioregions.py tests only untransformed vs cropland. Here the same out-of-fold design (knndm folds of
the labelled points, fold cache shared with 25_, out-of-fold whitener, cropland cut, adjacent selection and NIAPS
points from the other folds, 3 km exclusion, reference pool > 3 km from old fields, min of the sub-scores) scores
three kinds of held-out probes against held-out untransformed points:
  cropland   held-out cropland points (as 25_; repeated here as a check)
  invaded    held-out core NIAPS points of the bioregion (all nine 10 m cells invaded); they are removed from the
             invaded pool of that fold (the pool uses the other folds only) and from the untransformed probes
  adjacent   20% of the selected adjacent-bioregion naturals, drawn per fold; the adjacent pool of that fold is
             the other 80%
AUCs are unweighted (the TWCV weights exist for the labelled points only). Bioregions as reported (deploy.SKIP),
2022 embeddings as in 25_. For each probe kind, the AUC is given for the final DoR (min) and for the sub-score of
that pool alone.
Output: results/contrast_separation.json / .parquet. Run: pixi run python v8/62_contrast_separation.py
"""
import importlib.util
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import deploy
import lib
from lib import EMB

_s = importlib.util.spec_from_file_location("d25", lib.HERE / "25_deploy_all_bioregions.py")
d25 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(d25)
oc = d25.oc
unit_rows, fit_whitener = d25.unit_rows, d25.fit_whitener
ADJ_PROBE = 0.2


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan, len(pos), len(neg)
    y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    return float(roc_auc_score(y, np.r_[pos, neg])), len(pos), len(neg)


def region(name, target, df, oth_all, oth_u, adj, rng):
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < oc.MIN_LAB or crop.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND:
        return None
    X, xy = df[EMB].to_numpy(np.float32), df[["x", "y"]].to_numpy()
    keep_o = (oth_all["bioregion_id"] != target).to_numpy()
    oth = oth_all[keep_o].reset_index(drop=True)
    Xo_u, xyo = oth_u[keep_o], oth[["x", "y"]].to_numpy()
    X_u = unit_rows(X)
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    lab = np.flatnonzero(good | crop)
    fr_fold, fr_k, _, _ = d25.folds_and_weights(name, xy[lab], xy[aband])
    fold = np.full(len(df), -1)
    fold[lab] = fr_fold
    if min(int(((good | aband) & (fold != f)).sum()) for f in range(fr_k)) < d25.MIN_WHITEN:
        return None
    built = (role == "bad") & ~crop
    iav = df["iav"].to_numpy(float)
    far = df["d_old_m"].to_numpy(float) > lib.EXCL_M
    gi = np.flatnonzero(good & ~core)
    nat_probe = np.zeros(len(df), bool)
    nat_probe[gi if len(gi) <= oc.PROBE_CAP else rng.choice(gi, oc.PROBE_CAP, replace=False)] = True
    out = {k: [] for k in ("nat_min", "nat_conv", "nat_adj", "nat_inv", "crop_min", "crop_conv", "inv_min", "inv_inv",
                           "adj_min", "adj_adj")}
    for f in range(fr_k):
        W = fit_whitener(X[(good | aband) & (fold != f)], seed=lib.SEED)
        Z, Zo = unit_rows((X_u - W.mu) @ W.W), unit_rows((Xo_u - W.mu) @ W.W)
        sel, _ = oc.select_other(target, Z[good & (fold != f)], oth, Zo, adj, rng)
        ia = np.asarray(sel["D10_adj"])
        pa = rng.random(len(ia)) < ADJ_PROBE
        ia_pool, ia_probe = ia[~pa], ia[pa]
        G = np.flatnonzero(good & (fold != f))
        cv = iav[crop & (fold != f)]
        st = G[(iav[G] <= np.nanquantile(cv, d25.CUT)) & far[G]]
        if len(st) < d25.MIN_STABLE:
            continue
        Bi = np.flatnonzero((crop & (fold != f)) | built)
        cn = np.flatnonzero(core & (fold != f))
        use_inv = len(cn) >= lib.K and int(core.sum()) >= d25.MIN_NIAPS

        def subs(Zq, xyq):
            tk = lambda idx: oc.topk(Zq, xyq, Z[idx], xy[idx])       # noqa: E731
            mG = oc.mk(tk(st))
            t = {"conv": oc.dor(mG, oc.mk(tk(Bi)))}
            if len(ia_pool) >= lib.K:
                t["adj"] = oc.dor(mG, oc.mk(oc.topk(Zq, xyq, Zo[ia_pool], xyo[ia_pool])))
            if use_inv:
                t["inv"] = oc.dor(mG, oc.mk(tk(cn)))
            t["min"] = np.min(np.vstack(list(t.values())), axis=0)
            return t

        nan = lambda n: np.full(n, np.nan)                                # noqa: E731
        q = np.flatnonzero(nat_probe & (fold == f))
        if len(q):
            t = subs(Z[q], xy[q])
            for k in ("min", "conv", "adj", "inv"):
                out[f"nat_{k}"].append(t.get(k, nan(len(q))))
        q = np.flatnonzero(crop & (fold == f))
        if len(q):
            t = subs(Z[q], xy[q])
            out["crop_min"].append(t["min"])
            out["crop_conv"].append(t["conv"])
        q = np.flatnonzero(core & (fold == f))
        if len(q) and use_inv:
            t = subs(Z[q], xy[q])
            out["inv_min"].append(t["min"])
            out["inv_inv"].append(t["inv"])
        if len(ia_probe) and len(ia_pool) >= lib.K:
            t = subs(Zo[ia_probe], xyo[ia_probe])
            out["adj_min"].append(t["min"])
            out["adj_adj"].append(t["adj"])
    c = {k: (np.concatenate(v) if v else np.array([])) for k, v in out.items()}
    row = {"region": name}
    for kind, sub in (("crop", "conv"), ("inv", "inv"), ("adj", "adj")):
        row[f"auc_{kind}_min"], row["n_nat"], row[f"n_{kind}"] = auc(c["nat_min"], c[f"{kind}_min"])
        row[f"auc_{kind}_sub"] = auc(c[f"nat_{sub}"], c[f"{kind}_{sub}"])[0]
    print(f"{name:>4}: crop {row['auc_crop_min']:.3f}  inv {row['auc_inv_min']:.3f} (n {row['n_inv']})  "
          f"adj {row['auc_adj_min']:.3f} (n {row['n_adj']})", flush=True)
    return row


def main():
    t0 = time.time()
    rng = np.random.default_rng(lib.SEED)
    R, D, ids, tf = oc.core_grid()
    adj = oc.adjacency(R, ids)
    N = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet")
    N = N.merge(pd.read_parquet(lib.HERE / "data" / "old_field_dist_v3.parquet"), on="pid", how="left")
    N = N.merge(pd.read_parquet(lib.HERE / "data" / "niaps_national_v3.parquet")[["pid", "niaps_frac3"]], on="pid",
                how="left")
    N["niaps_frac3"] = N["niaps_frac3"].fillna(0.0)
    N["core_km"] = oc.core_km(N, R, D, ids, tf)
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    oth_u = unit_rows(oth_all[EMB].to_numpy(np.float32))
    rows = []
    for b, df in N.groupby("bioregion_id"):
        if int(b) in d25.SKIP or int(b) in deploy.SKIP:
            continue
        r = region(str(int(b)), int(b), df.reset_index(drop=True), oth_all, oth_u, adj, rng)
        if r:
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_parquet(lib.HERE / "results" / "contrast_separation.parquet", index=False)
    summ = {c: {"median": float(res[c].median()), "min": float(res[c].min()), "n_bioregions": int(res[c].notna().sum())}
            for c in res.columns if c.startswith("auc_")}
    (lib.HERE / "results" / "contrast_separation.json").write_text(
        json.dumps({"summary": summ, "regions": res.to_dict("records")}, indent=1, default=float))
    print(json.dumps(summ, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
