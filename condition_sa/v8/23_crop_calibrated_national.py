"""v8 23: the cropland-calibrated stable-good-pool design in every bioregion.

Design under test (from 22): good = naturals quieter (inter-annual change `iav`) than the
p-th percentile of CROPLAND points (p = 2% and 5%), bad = converted (+ adjacent-bioregion
naturals >= 10 km from a boundary). Compared per bioregion with the baseline (all natural
vs converted) and F2 (stable quarter vs converted + 10% most variable naturals).
Judged as 08 / 12: natural vs cropland, out of fold (knndm folds, TWCV weights). For each
held-out fold the cropland threshold, the pools and the adjacent selection use the other
folds only. This is a separation check, not a condition test (these regions have no
condition plots), and a stable-vs-cropland rule is partly circular on `iav` -- read it as
"does the design break anywhere", plus how much of each region's naturals it keeps.
Output: v8/results/crop_cal_bioregions.parquet, crop_cal_national.json
"""
import importlib.util, json, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import lib
from lib import EMB
def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
oc = load("12_other_cores.py", "oc")
from condition.folds import knndm_folds
from condition.whiten import fit_whitener
import knndm
OUT = lib.HERE / "results"
EXCL = lib.EXCL_M
MIN_STABLE = 100
RULES = ["baseline", "F2", "crop2", "crop5", "crop2+adj", "crop5+adj", "crop2+adj+unst50"]


def region(name, target, df, oth_all, adj, rng):
    t0 = time.time()
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < oc.MIN_LAB or crop.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND:
        return None
    W = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), seed=lib.SEED)
    Z, xy = W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy()
    oth = oth_all[oth_all["bioregion_id"] != target].reset_index(drop=True)
    Zo, xyo = W(oth[EMB].to_numpy(np.float32)), oth[["x", "y"]].to_numpy()
    sel, _ = oc.select_other(target, Z[good], oth, Zo, adj, rng)
    ia = sel["D10_adj"]
    lab = np.flatnonzero(good | crop)
    fr = knndm_folds(xy[lab], xy[aband], seed=lib.SEED)
    tw = knndm.twcv_weights(xy[lab], xy[aband], fr.fold)
    fold = np.full(len(df), -1); fold[lab] = fr.fold
    wt = np.full(len(df), np.nan); wt[lab] = tw.weights
    probe = crop.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= oc.PROBE_CAP else rng.choice(gi, oc.PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    iav = df["iav"].to_numpy(float)
    S = {r: np.full(len(df), np.nan) for r in RULES}
    kept = {"crop2": [], "crop5": []}
    for f in range(fr.k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        Gm = good & (fold != f)
        Bi = np.flatnonzero((crop & (fold != f)) | built)
        G = np.flatnonzero(Gm)
        cv = iav[crop & (fold != f)]
        tk = lambda idx: oc.topk(Z[q], xy[q], Z[idx], xy[idx])          # noqa: E731
        tB, tG = tk(Bi), tk(G)
        mB, mG = oc.mk(tB), oc.mk(tG)
        S["baseline"][q] = oc.dor(mG, mB)
        v = -iav[G]
        hi = G[v >= np.nanquantile(v, 0.75)]; lo = G[v <= np.nanquantile(v, 0.10)]
        S["F2"][q] = oc.dor(oc.mk(tk(hi)), oc.mk(tB, tk(lo)))
        tO = oc.topk(Z[q], xy[q], Zo[ia], xyo[ia]) if len(ia) >= 25 else None
        for tag, p in (("crop2", 0.02), ("crop5", 0.05)):
            st = G[iav[G] <= np.nanquantile(cv, p)]
            kept[tag].append(len(st) / len(G))
            if len(st) < MIN_STABLE:
                continue
            tS = tk(st)
            S[tag][q] = oc.dor(oc.mk(tS), mB)
            if tO is not None:
                S[tag + "+adj"][q] = oc.dor(oc.mk(tS), oc.mk(tB, tO))
                if tag == "crop2":
                    un = G[iav[G] >= np.nanquantile(cv, 0.50)]
                    if len(un) >= 25:
                        S["crop2+adj+unst50"][q] = oc.dor(oc.mk(tS), oc.mk(tB, tO, tk(un)))
    m = probe & (fold >= 0)
    y = good[m]
    rows = []
    base = oc.wauc(y, S["baseline"][m], wt[m]); f2 = oc.wauc(y, S["F2"][m], wt[m])
    for r in RULES:
        a = oc.wauc(y, S[r][m], wt[m])
        rows.append({"region": name, "rule": r, "auc_twcv": a, "d_vs_base": a - base, "d_vs_F2": a - f2,
                     "n_natural": int(y.sum()), "n_crop": int((~y).sum()), "n_adj": int(len(ia)),
                     "kept_crop2": float(np.mean(kept["crop2"])), "kept_crop5": float(np.mean(kept["crop5"])),
                     "scored_share": float(np.isfinite(S[r][m]).mean())})
    print(f"{name:>18}: nat {int(y.sum()):5d} crop {int((~y).sum()):5d} adj {len(ia):4d}  " +
          "  ".join(f"{r} {x['auc_twcv']:.3f}" for r, x in zip(RULES, rows)) +
          f"  kept2 {np.mean(kept['crop2']):.2f} kept5 {np.mean(kept['crop5']):.2f} ({time.time()-t0:.0f}s)", flush=True)
    return rows


def main():
    t0 = time.time()
    rng = np.random.default_rng(lib.SEED)
    R, D, ids, tf = oc.core_grid(); adj = oc.adjacency(R, ids)
    N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    N["core_km"] = oc.core_km(N, R, D, ids, tf)
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    rows = []
    for b, df in N.groupby("bioregion_id"):
        r = region(str(int(b)), int(b), df.reset_index(drop=True), oth_all, adj, rng)
        if r: rows += r
    Tb = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    Tb = Tb[(Tb["set"] == "national") & (Tb["bioregion_id"] == 20)].reset_index(drop=True)
    r = region("20-thicket-blocks", 20, Tb, oth_all, adj, rng)
    if r: rows += r
    res = pd.DataFrame(rows); res.to_parquet(OUT / "crop_cal_bioregions.parquet", index=False)
    summ = []
    for ru, g in res.groupby("rule"):
        row = {"rule": ru, "n": int(g["auc_twcv"].notna().sum()), "median_auc": float(g["auc_twcv"].median()),
               "min_auc": float(g["auc_twcv"].min()), "scored_share_median": float(g["scored_share"].median())}
        for ref, col in (("base", "d_vs_base"), ("F2", "d_vs_F2")):
            x = g[col].dropna()
            row.update({f"median_d_{ref}": float(x.median()), f"better_{ref}": int((x > 5e-4).sum()),
                        f"worse_{ref}": int((x < -5e-4).sum()), f"worst_{ref}": float(x.min()),
                        f"p_{ref}": float(wilcoxon(x).pvalue) if (x != 0).any() else 1.0})
        summ.append(row)
    summ = pd.DataFrame(summ).set_index("rule").loc[RULES]
    kept = res[res["rule"] == "baseline"][["region", "n_natural", "n_crop", "n_adj", "kept_crop2", "kept_crop5"]]
    (OUT / "crop_cal_national.json").write_text(json.dumps({"summary": summ.reset_index().to_dict("records")}, indent=1))
    with pd.option_context("display.width", 250):
        print(summ.round(3).to_string())
        print("\nshare of naturals kept by the cropland cut (median / min / max):")
        print(kept[["kept_crop2", "kept_crop5"]].describe().loc[["50%", "min", "max"]].round(3).to_string())
        w = res[(res.rule == "crop2+adj") & (res.d_vs_base < -0.02)]
        print("\nregions where crop2+adj loses > 0.02 AUC vs baseline:\n", w[["region", "auc_twcv", "d_vs_base", "n_natural", "n_crop", "kept_crop2"]].round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
