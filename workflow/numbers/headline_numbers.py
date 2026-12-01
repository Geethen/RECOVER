"""Headline numbers of the article for both class scopes: bioregion and hybrid (local with bioregion fallback).

The reported scope is the bioregion scope ("bio": cls_bio, dor_bio, lo_bio, hi_bio and the bioregion thresholds); the
hybrid ("hyb") is a sensitivity analysis. scorer.REPORT_SCOPE (env DOR_REPORT_SCOPE, default "bio") names the headline
scope. This script computes BOTH scopes into headline_numbers.json (keys "bio" and "hyb"); the output records the
headline scope under "report_scope", and downstream readers take [scorer.REPORT_SCOPE].

Hybrid rule: a pixel (or national sample point) takes its local score -- DoR, 95% interval, class against the local
threshold of its bioregion -- when it has one (a ring of >= 25 stable untransformed and >= 25 converted points within
8 km, widened until it holds them, scoring/score_oldfields.py), and otherwise its bioregion score against the bioregion threshold. The rule is
applied per year; local coverage is the same in 2022 and 2025. No scores are recomputed: everything comes from the
old-field scoring outputs (main, all-untransformed and no-NIAPS runs).

Every article number that depends on the condition class is recomputed for both scopes:
  overall class shares 2022/2025 and per biome; trajectory group x class (area and shares); unreported bioregions;
  all-untransformed reference; Hamed-Rao / FDR trend tests; out-of-fold and shifted thresholds; no-NIAPS score;
  2022 -> 2025 transitions and the matched persistence benchmarks.
DOR_REPORT_ADD=28,29,74 also reports those scorer.SKIP bioregions (the "expected stable untransformed < 500" rule is
not applied to them) -> results/headline_numbers_add<ids>.json, with the reported area per biome.

Inputs: results/oldfield_scores/, results/oldfield_scores_allnat/, results/oldfield_scores_noniaps/,
        results/oldfield_scores_thresholds_<year>.json, results/trajectory_gpp_svh_hr.parquet,
        data/extracted/aef/abandoned/points.parquet
Outputs: results/headline_numbers.json
Run: pixi run python workflow/numbers/headline_numbers.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import paths
import scorer
import shared

R = paths.RESULTS
HA = 0.09
CLS = ("good", "indistinguishable", "poor")
SCOPES = ("bio", "hyb")
ADD = [int(x) for x in os.environ.get("DOR_REPORT_ADD", "").split(",") if x]
SKIP = [b for b in scorer.SKIP if b not in ADD]
TAG = f"_add{'_'.join(map(str, ADD))}" if ADD else ""
pc = paths.load_script("numbers/matrix_checks.py", "pc")
GROUPS = pc.pm.GROUPS
ORDER = pc.pm.ORDER


def classify(lo, hi, thr):
    return np.where(~np.isfinite(lo) | ~np.isfinite(thr), "no_data",
                    np.where(lo > thr, "good", np.where(hi < thr, "poor", "indistinguishable")))


def shares(c):
    c = pd.Series(np.asarray(c))
    c = c[c != "no_data"]
    return {k: round(float((c == k).mean()), 4) for k in CLS} | {"area_kha": round(len(c) * HA / 1e3, 1)}


def thr_of(bio, thr, key):
    return pd.Series(bio).map(lambda b: thr.get(str(int(b)), {}).get(key, np.nan)).to_numpy(float)


def add_hybrid(df, thr, sfx=""):
    """dor/lo/hi/thr/cls for scopes bio, loc and hyb (columns <x>_<scope><sfx>); hyb = loc where loc is scored.
    Also <x>_rep<sfx> = the columns of the REPORTED scope (scorer.REPORT_SCOPE, default bio), which the reporting
    scripts use as the headline class."""
    for sc in ("bio", "loc"):
        df[f"thr_{sc}{sfx}"] = thr_of(df.bioregion_id, thr, sc)
        df[f"cls_{sc}{sfx}"] = classify(df[f"lo_{sc}{sfx}"].to_numpy(float), df[f"hi_{sc}{sfx}"].to_numpy(float),
                                        df[f"thr_{sc}{sfx}"].to_numpy())
    use = (df[f"cls_loc{sfx}"] != "no_data").to_numpy()
    df[f"use_loc{sfx}"] = use
    for x in ("dor", "lo", "hi", "thr", "cls"):
        df[f"{x}_hyb{sfx}"] = np.where(use, df[f"{x}_loc{sfx}"], df[f"{x}_bio{sfx}"])
        df[f"{x}_rep{sfx}"] = df[f"{x}_{scorer.REPORT_SCOPE}{sfx}"]
    return df


def read_px(pattern, cols):
    fs = [f for f in glob.glob(str(R / pattern)) if ".tmp" not in os.path.basename(f)]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)


def youden(sc, y):          # same Youden cut-off as in scoring/score_oldfields.py
    ok = np.isfinite(sc)
    sc, y = sc[ok], y[ok]
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    o = np.argsort(-sc)
    so = sc[o]
    jj = np.cumsum(y[o]) / y.sum() - np.cumsum(~y[o]) / (~y).sum()
    end = np.r_[so[1:] != so[:-1], True]
    return float(so[int(np.argmax(np.where(end, jj, -np.inf)))])


def main():
    pts = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    tr = pd.read_parquet(R / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class", "traj_hr",
                                                                      "traj_hr_fdr"])
    d = pts.drop(columns=["lon", "lat"]).merge(tr, on=["lon5", "lat5"], how="inner").drop(columns=["lon5", "lat5"])
    del pts, tr
    d = d[d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()]
    sc_cols = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]
    thr = {y: json.loads((R / f"oldfield_scores_thresholds_{y}.json").read_text()) for y in (2022, 2025)}
    for y in (2022, 2025):
        s = read_px(f"oldfield_scores/{y}_*.parquet", ["pid", "bioregion_id"] + sc_cols)
        if y == 2025:
            s = s.drop(columns="bioregion_id")
        s = s.rename(columns={c: f"{c}_{y}" for c in sc_cols})
        d = d.merge(s, on="pid", how="inner")
    for y in (2022, 2025):
        d = add_hybrid(d, thr[y], f"_{y}")
    g = d.traj_class.astype(int).map(GROUPS)
    g[d.traj_class.isin([1, 2, 3]) & (d.niaps == 1)] = "invaded candidate"
    d["group"] = g
    d["biome"] = d.bioregion_id.astype(int).map(pc.BIOME).fillna("other")
    d["reported"] = ~d.bioregion_id.isin(SKIP)
    pos = d.traj_class.isin([1, 2, 3]) & (d.niaps == 0)
    rep = d.reported
    out = {"report_scope": scorer.REPORT_SCOPE,   # headline scope: bio (hyb = sensitivity)
           "rule": "local score where the pixel has one (ring from 8 km, widened as needed), else bioregion score",
           "n_pixels_reported": int(rep.sum()),
           "local_share_reported": {y: round(float(d.loc[rep, f"use_loc_{y}"].mean()), 4) for y in (2022, 2025)},
           "local_area_Mha_reported": round(float(d.loc[rep, "use_loc_2022"].sum() * HA / 1e6), 3),
           "local_share_positive_trend": round(float(d.loc[rep & pos, "use_loc_2022"].mean()), 4),
           "local_area_kha_positive_trend": round(float(d.loc[rep & pos, "use_loc_2022"].sum() * HA / 1e3), 1),
           "local_same_both_years": round(float((d.use_loc_2022 == d.use_loc_2025).mean()), 6),
           "skip": SKIP, "area_kha_all": round(len(d) * HA / 1e3, 1),
           "reported_by_biome_kha": {b: [round(float(x.reported.sum() * HA / 1e3), 1), round(len(x) * HA / 1e3, 1)]
                                     for b, x in d.groupby("biome")}}

    # 3.3 overall and per biome; 3.4 trajectory groups
    for sc in SCOPES:
        o = {}
        for y in (2022, 2025):
            o[f"all_{y}"] = shares(d.loc[rep, f"cls_{sc}_{y}"])
            o[f"groups_{y}"] = {grp: shares(d.loc[rep & (d.group == grp), f"cls_{sc}_{y}"]) for grp in ORDER}
            o[f"groups_{y}"]["positive-trend land"] = shares(d.loc[rep & pos, f"cls_{sc}_{y}"])
            o[f"area_kha_{y}"] = {grp: {k: round(float(((d.group == grp) & rep & (d[f"cls_{sc}_{y}"] == k)).sum()
                                                       * HA / 1e3), 1) for k in CLS} for grp in ORDER}
            o[f"area_kha_{y}"]["positive-trend land"] = {
                k: round(float((pos & rep & (d[f"cls_{sc}_{y}"] == k)).sum() * HA / 1e3), 1) for k in CLS}
        o["max_abs_diff_pp_2022_2025"] = round(max(abs(o["all_2022"][k] - o["all_2025"][k]) for k in CLS) * 100, 2)
        o["biome_2022"] = {b: shares(x[f"cls_{sc}_2022"]) for b, x in d[rep].groupby("biome")}
        o["unreported_positive_trend_2022"] = shares(d.loc[~rep & pos, f"cls_{sc}_2022"])
        o["unreported_all_2022"] = shares(d.loc[~rep, f"cls_{sc}_2022"])
        for col in ("traj_hr", "traj_hr_fdr"):
            o[f"trend_{col}"] = shares(d.loc[rep & d[col].isin([1, 2, 3]) & (d.niaps == 0), f"cls_{sc}_2022"])
        out[sc] = o

    # all-untransformed reference (2022)
    an = read_px("oldfield_scores_allnat/allnat_2022_*.parquet", ["pid", "bioregion_id"] + sc_cols)
    an = add_hybrid(an, json.loads((R / "allnat_oldfield_scores_thresholds_2022.json").read_text())).set_index("pid")
    for sc in SCOPES:
        c = an[f"cls_{sc}"].reindex(d.pid).to_numpy()
        c = np.where(pd.isna(c), "no_data", c)
        out[sc]["all_naturals_2022"] = {"positive-trend land": shares(c[(rep & pos).to_numpy()]),
                                        "stable": shares(c[(rep & (d.group == "stable")).to_numpy()]),
                                        "degrading": shares(c[(rep & (d.group == "degrading")).to_numpy()])}
    del an
    # no-NIAPS score (two terms), refitted thresholds, 2022
    nn = read_px("oldfield_scores_noniaps/noniaps_2022_*.parquet", ["pid", "bioregion_id"] + sc_cols)
    nn = add_hybrid(nn, json.loads((R / "noniaps_oldfield_scores_thresholds_2022.json").read_text())).set_index("pid")
    for sc in SCOPES:
        c = nn[f"cls_{sc}"].reindex(d.pid).to_numpy()
        c = np.where(pd.isna(c), "no_data", c)
        out[sc]["no_niaps_2022"] = {"positive-trend land": shares(c[(rep & pos).to_numpy()]),
                                    "invaded candidate": shares(c[(rep & (d.group == "invaded candidate")).to_numpy()])}
    del nn

    # thresholds: out of fold (5 folds of national 10 km blocks) and shifted
    C = pd.read_parquet(R / "oldfield_scores_national_2022.parquet",
                        columns=["pid", "role", "bioregion_id", "cultivated_test", "stable", "reported"] + sc_cols)
    C = C.merge(pd.read_parquet(paths.POINTS / "national_points_v3.parquet", columns=["pid", "block", "iav_1721"]),
                on="pid")
    C = C[~C.bioregion_id.isin(SKIP) & C.dor_bio.notna()].reset_index(drop=True)
    C = add_hybrid(C, thr[2022])
    rng = np.random.default_rng(shared.SEED)
    blocks = C.block.astype(str).unique()
    fold_of = dict(zip(blocks, rng.integers(0, 5, len(blocks))))
    C["fold"] = C.block.astype(str).map(fold_of)
    keep = (C.stable | (C.role == "bad")).to_numpy()
    crop = ((C.role == "bad") & C.cultivated_test.astype(bool)).to_numpy()
    fold_thr = {"bio": {}, "loc": {}}
    oof = {k: np.full(len(C), np.nan) for k in ("bio", "loc")}
    for b, gC in C[keep].groupby("bioregion_id"):
        for s_ in ("bio", "loc"):
            ths = []
            for f in range(5):
                tr_ = gC[gC.fold != f]
                th = youden(tr_[f"dor_{s_}"].to_numpy(float), tr_.stable.to_numpy())
                ths.append(th)
                oof[s_][gC.index[gC.fold == f]] = th
            fold_thr[s_][int(b)] = ths
    tb = lambda s_, bio, fn: bio.map(lambda b: fn(fold_thr[s_].get(int(b), [np.nan]))
                                     if np.isfinite(fold_thr[s_].get(int(b), [np.nan])).any() else np.nan
                                     ).to_numpy(float)
    m = (rep & pos).to_numpy()
    p = d[m]
    for sc in SCOPES:
        if sc == "bio":
            o_cls = classify(C.lo_bio.to_numpy(), C.hi_bio.to_numpy(), oof["bio"])
            ins = C.cls_bio.to_numpy()
            lo_, hi_, t0 = p.lo_bio_2022.to_numpy(), p.hi_bio_2022.to_numpy(), p.thr_bio_2022.to_numpy()
            t_lo, t_hi = tb("bio", p.bioregion_id, np.nanmin), tb("bio", p.bioregion_id, np.nanmax)
        else:
            u = C.use_loc.to_numpy()
            o_cls = classify(C.lo_hyb.to_numpy(float), C.hi_hyb.to_numpy(float), np.where(u, oof["loc"], oof["bio"]))
            ins = C.cls_hyb.to_numpy()
            up = p.use_loc_2022.to_numpy()
            lo_, hi_, t0 = (p.lo_hyb_2022.to_numpy(float), p.hi_hyb_2022.to_numpy(float),
                            p.thr_hyb_2022.to_numpy(float))
            t_lo = np.where(up, tb("loc", p.bioregion_id, np.nanmin), tb("bio", p.bioregion_id, np.nanmin))
            t_hi = np.where(up, tb("loc", p.bioregion_id, np.nanmax), tb("bio", p.bioregion_id, np.nanmax))
        out[sc]["threshold"] = {
            "oof_vs_insample": {"stable naturals good": [round(float((o_cls[C.stable] == "good").mean()), 4),
                                                         round(float((ins[C.stable] == "good").mean()), 4)],
                                "cropland poor": [round(float((o_cls[crop] == "poor").mean()), 4),
                                                  round(float((ins[crop] == "poor").mean()), 4)]},
            "fold_lowest": shares(classify(lo_, hi_, t_lo)), "fold_highest": shares(classify(lo_, hi_, t_hi)),
            "shift": {f"{dt:+.3f}": shares(classify(lo_, hi_, t0 + dt)) for dt in (-0.02, -0.01, -0.005, 0.0,
                                                                                   0.005, 0.01, 0.02)}}

    # persistence 2022 -> 2025: transitions and matched benchmarks
    n25 = pd.read_parquet(R / "oldfield_scores_national_2025.parquet", columns=["pid"] + sc_cols)
    nat = C[C.role == "good"].merge(n25.rename(columns={c: f"{c}_25" for c in sc_cols}), on="pid")
    nat = add_hybrid(nat, thr[2025], "_25")
    crp = C[crop]
    cut = crp.groupby("bioregion_id").iav_1721.quantile(scorer.CUT)
    nat["stable_1721"] = nat.iav_1721 <= nat.bioregion_id.map(cut)
    bench = {"nonstable_1725": ~nat.stable, "all": nat.stable | ~nat.stable, "stable_1721": nat.stable_1721}
    for sc in SCOPES:
        a = d[rep & pos].copy()
        a["c22"], a["c25"] = a[f"cls_{sc}_2022"], a[f"cls_{sc}_2025"]
        a = a[(a.c22 != "no_data") & (a.c25 != "no_data")]
        n = nat.copy()
        n["c22"], n["c25"] = n[f"cls_{sc}"], n[f"cls_{sc}_25"]
        for df, lo, hi, th in ((a, f"lo_{sc}_2022", f"hi_{sc}_2022", f"thr_{sc}_2022"),
                               (n, f"lo_{sc}", f"hi_{sc}", f"thr_{sc}")):
            df["margin"] = np.where(df.c22 == "good", df[lo] - df[th],
                                    np.where(df.c22 == "poor", df[th] - df[hi], np.nan))
        P = {"transitions": {c: a.loc[a.c22 == c, "c25"].value_counts(normalize=True).round(4).to_dict()
                             for c in CLS}}
        for cls in ("good", "poor"):
            a_ = a[a.c22 == cls]
            edges = np.unique(np.nanquantile(a_.margin.astype(float), np.linspace(0, 1, 11)))
            binf = lambda mm: np.clip(np.searchsorted(edges, mm) - 1, 0, len(edges) - 2)
            a_ = a_.assign(bin=binf(a_.margin.astype(float)))
            o = {"old_fields_observed": round(float((a_.c25 == cls).mean()), 4)}
            for name, sel in bench.items():
                n_ = n[sel & (n.c22 == cls)]
                n_ = n_.assign(bin=binf(n_.margin.astype(float)))
                rate = n_.assign(k=n_.c25 == cls).groupby(["bioregion_id", "bin"]).k.agg(["mean", "size"])
                rate = rate[rate["size"] >= 10]["mean"]
                exp = rate.reindex(pd.MultiIndex.from_arrays([a_.bioregion_id, a_.bin])).to_numpy()
                ok = np.isfinite(exp)
                o[name] = {"unmatched": round(float((n_.c25 == cls).mean()), 4),
                           "matched_expected": round(float(np.nanmean(exp)), 4),
                           "old_fields_on_matched": round(float((a_.c25[ok] == cls).mean()), 4),
                           "matched_share": round(float(ok.mean()), 4)}
            P[f"{cls} in 2022"] = o
        out[sc]["persistence"] = P

    (R / f"headline_numbers{TAG}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
