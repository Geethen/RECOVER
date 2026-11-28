"""Robustness of the headline "improving but still poor" (reviewer round 2, 2026-10-18).

Headline = among uninvaded recovery candidates (GPP and/or height up, not in a NIAPS cell; still natural in SANLC
2022; reported bioregions), the share of area classed good / indistinguishable / poor in 2022.

  A  trend test: candidates from plain Mann-Kendall (30_), Hamed-Rao corrected, Hamed-Rao + BH-FDR (50_)
  B  threshold: (i) spatially out-of-fold Youden thresholds (national-sample 10 km blocks in 5 groups; each fold's
     threshold fitted on the other folds) -> OOF class rates of stable naturals and cropland, and the headline
     under the lowest and highest fold threshold; (ii) the headline with the threshold shifted by +-0.005, 0.01,
     0.02 raw DoR; (iii) good pool = all naturals (41_ with V8_ALL_NATURALS=1), if that run exists
  C  persistence 2022 -> 2025 matched on the 2022 margin: abandoned pixels vs national natural sample points that
     are not stable naturals (the stable ones are the good pool), within bioregion and margin decile; full 3x3
     transitions; median change in raw DoR. Bioregion score.
Output: results/paper_robustness.json. Run: pixi run python v8/49_paper_robustness.py
"""
import glob
import json
import re

import numpy as np
import pandas as pd

import deploy
import lib

R = lib.HERE / "results"
HA = 0.09
CLS = ("good", "indistinguishable", "poor")


def classify(lo, hi, thr):
    return np.where(~np.isfinite(lo) | ~np.isfinite(thr), "no_data",
                    np.where(lo > thr, "good", np.where(hi < thr, "poor", "indistinguishable")))


def shares(c):
    c = pd.Series(c)
    c = c[c != "no_data"]
    return {k: round(float((c == k).mean()), 4) for k in CLS} | {"area_kha": round(len(c) * HA / 1e3, 1)}


def load_pixels(tag=""):
    cols = ["pid", "bioregion_id", "dor_bio", "lo_bio", "hi_bio", "cls_bio", "dor_loc", "lo_loc", "hi_loc", "cls_loc"]
    out = {}
    for y in (2022, 2025):
        fs = [f for f in glob.glob(str(R / f"v8_local{tag}" / f"*{y}_*.parquet")) if "tmp" not in f]
        if not fs:
            continue
        s = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
        out[y] = s.set_index("pid")
    return out


def main():
    pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    tr = pd.read_parquet(R / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class", "traj_hr",
                                                                      "traj_hr_fdr"])
    px = load_pixels()
    d = pts.drop(columns=["lon", "lat"]).merge(tr, on=["lon5", "lat5"], how="inner").set_index("pid")
    d = d.join(px[2022], how="inner").join(px[2025][["dor_bio", "lo_bio", "hi_bio", "cls_bio"]], rsuffix="_25")
    d = d[~d.bioregion_id.isin(list(deploy.SKIP)) & d.sanlc_2022.isin([1, 2])]
    unin = d.niaps == 0
    thr22 = json.loads((R / "v8_local_thresholds_2022.json").read_text())
    tb = d.bioregion_id.map(lambda b: thr22.get(str(int(b)), {}).get("bio", np.nan)).to_numpy(float)
    res = {"population_pixels": int(len(d))}

    # A ---------------------------------------------------------------- trend test
    A = {}
    for col in ("traj_class", "traj_hr", "traj_hr_fdr"):
        cand = d[col].isin([1, 2, 3]) & unin
        A[col] = {sc: shares(d.loc[cand, f"cls_{sc}"].astype(str)) for sc in ("bio", "loc")}
        A[col]["share_of_population"] = round(float(cand.mean()), 4)
    res["A_trend_test"] = A
    cand = d.traj_class.isin([1, 2, 3]) & unin

    # B ---------------------------------------------------------------- threshold
    C = pd.read_parquet(R / "v8_local_national_2022.parquet")
    C = C.merge(pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "block"]), on="pid")
    C = C[C.reported & C.dor_bio.notna()].reset_index(drop=True)
    rng = np.random.default_rng(lib.SEED)
    blocks = C.block.astype(str).unique()
    fold_of = dict(zip(blocks, rng.integers(0, 5, len(blocks))))
    C["fold"] = C.block.astype(str).map(fold_of)
    def youden(sc, y):          # as 41_v8_local.youden
        ok = np.isfinite(sc)
        sc, y = sc[ok], y[ok]
        if y.sum() < 10 or (~y).sum() < 10:
            return np.nan
        o = np.argsort(-sc)
        so = sc[o]
        jj = np.cumsum(y[o]) / y.sum() - np.cumsum(~y[o]) / (~y).sum()
        end = np.r_[so[1:] != so[:-1], True]      # cut only after a complete group of tied scores
        return float(so[int(np.argmax(np.where(end, jj, -np.inf)))])
    keep = C.stable | (C.role == "bad")
    oof_cls = np.full(len(C), "no_data", dtype=object)
    fold_thr = {}
    for b, g in C[keep].groupby("bioregion_id"):
        ths = []
        for f in range(5):
            tr_ = g[g.fold != f]
            th = youden(tr_.dor_bio.to_numpy(float), tr_.stable.to_numpy())
            ths.append(th)
            te = g.index[g.fold == f]
            oof_cls[te] = classify(C.loc[te, "lo_bio"].to_numpy(), C.loc[te, "hi_bio"].to_numpy(),
                                   np.full(len(te), th))
        fold_thr[int(b)] = ths
    ins = classify(C.lo_bio.to_numpy(), C.hi_bio.to_numpy(),
                   C.bioregion_id.map(lambda b: thr22.get(str(int(b)), {}).get("bio", np.nan)).to_numpy(float))
    crop = (C.role == "bad") & C.cultivated_test.astype(bool)
    B = {"oof_vs_insample": {
        "stable naturals good": [round(float((oof_cls[C.stable] == "good").mean()), 4),
                                 round(float((ins[C.stable] == "good").mean()), 4)],
        "cropland poor": [round(float((oof_cls[crop] == "poor").mean()), 4), round(float((ins[crop] == "poor").mean()), 4)],
        "note": "[out-of-fold, in-sample]; 5 folds of national-sample 10 km blocks"}}
    lo_t = d.bioregion_id.map(lambda b: np.nanmin(fold_thr.get(int(b), [np.nan]))).to_numpy(float)
    hi_t = d.bioregion_id.map(lambda b: np.nanmax(fold_thr.get(int(b), [np.nan]))).to_numpy(float)
    m = cand.to_numpy()
    B["headline_fold_threshold_range"] = {
        "lowest": shares(classify(d.lo_bio.to_numpy()[m], d.hi_bio.to_numpy()[m], lo_t[m])),
        "deployed": shares(d.loc[cand, "cls_bio"].astype(str)),
        "highest": shares(classify(d.lo_bio.to_numpy()[m], d.hi_bio.to_numpy()[m], hi_t[m]))}
    B["headline_threshold_shift"] = {f"{dt:+.3f}": shares(classify(d.lo_bio.to_numpy()[m], d.hi_bio.to_numpy()[m],
                                                                   tb[m] + dt))
                                     for dt in (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02)}
    B["threshold_iqr_raw"] = float(np.subtract(*np.nanpercentile(d.dor_bio, [75, 25])))
    # never read a half-written run: the newest all-naturals log must report the finished 2022 pass
    logs = sorted((lib.HERE / "logs").glob("logs_41*allnat*.log"), key=lambda f: f.stat().st_mtime)
    done = bool(logs) and re.search(r"^2022: [\d,]+ pixels in", logs[-1].read_text(), re.M) is not None
    an = load_pixels("_allnat") if done else {}
    if 2022 in an:
        a = an[2022].reindex(d.index[cand])
        B["good_pool_all_naturals"] = {sc: shares(a[f"cls_{sc}"].astype(str)) for sc in ("bio", "loc")}
        B["good_pool_all_naturals"]["n_pixels"] = int(a.cls_bio.notna().sum())
    res["B_threshold"] = B

    # C ---------------------------------------------------------------- matched persistence (bioregion score)
    nat = C[(C.role == "good") & ~C.stable][["pid", "bioregion_id", "dor_bio", "lo_bio", "hi_bio"]].copy()
    n25 = pd.read_parquet(R / "v8_local_national_2025.parquet", columns=["pid", "dor_bio", "lo_bio", "hi_bio"])
    nat = nat.merge(n25, on="pid", suffixes=("", "_25"))
    thr25 = json.loads((R / "v8_local_thresholds_2025.json").read_text())
    t22 = lambda s: s.bioregion_id.map(lambda b: thr22.get(str(int(b)), {}).get("bio", np.nan)).to_numpy(float)
    t25 = lambda s: s.bioregion_id.map(lambda b: thr25.get(str(int(b)), {}).get("bio", np.nan)).to_numpy(float)
    for df in (nat,):
        df["c22"] = classify(df.lo_bio.to_numpy(), df.hi_bio.to_numpy(), t22(df))
        df["c25"] = classify(df.lo_bio_25.to_numpy(), df.hi_bio_25.to_numpy(), t25(df))
    ab = d[~d.dor_bio.isna()].copy()
    ab["c22"], ab["c25"] = ab.cls_bio.astype(str), ab.cls_bio_25.astype(str)
    ab["grp"] = np.where(ab.traj_class.isin([1, 2, 3]) & (ab.niaps == 0), "improving", "other abandoned")
    for df in (nat, ab):
        df["margin"] = np.where(df.c22 == "good", df.lo_bio - t22(df), np.where(df.c22 == "poor", t22(df) - df.hi_bio,
                                                                                  np.nan))
    Cm = {}
    for cls in ("good", "poor"):
        a_ = ab[ab.c22 == cls]
        n_ = nat[nat.c22 == cls]
        edges = np.unique(np.nanquantile(a_.margin, np.linspace(0, 1, 11)))
        a_ = a_.assign(bin=np.clip(np.searchsorted(edges, a_.margin) - 1, 0, len(edges) - 2))
        n_ = n_.assign(bin=np.clip(np.searchsorted(edges, n_.margin) - 1, 0, len(edges) - 2))
        cell_rate = n_.assign(keep=n_.c25 == cls).groupby(["bioregion_id", "bin"]).keep.agg(["mean", "size"])
        cell_rate = cell_rate[cell_rate["size"] >= 10]["mean"]
        out = {"natural_unmatched": round(float((n_.c25 == cls).mean()), 4), "n_natural": int(len(n_))}
        for grp, g in a_.groupby("grp"):
            key = pd.MultiIndex.from_arrays([g.bioregion_id, g.bin])
            exp = cell_rate.reindex(key).to_numpy()
            ok = np.isfinite(exp)
            out[grp] = {"observed": round(float((g.c25 == cls).mean()), 4),
                        "observed_on_matched": round(float((g.c25[ok] == cls).mean()), 4),
                        "natural_expected_matched": round(float(np.nanmean(exp)), 4),
                        "matched_share": round(float(ok.mean()), 4),
                        "transitions": g.c25.value_counts(normalize=True).round(4).to_dict(),
                        "median_delta_dor": round(float((g.dor_bio_25 - g.dor_bio).median()), 4)}
        out["natural_transitions"] = n_.c25.value_counts(normalize=True).round(4).to_dict()
        out["natural_median_delta_dor"] = round(float((n_.dor_bio_25 - n_.dor_bio).median()), 4)
        Cm[f"{cls} in 2022"] = out
    res["C_persistence_matched"] = Cm
    (R / "paper_robustness.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
