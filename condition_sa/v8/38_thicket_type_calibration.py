"""v8 38: would the deployed v8 benefit from a calibration per thicket type instead of one national curve?

Deployed v8 (deploy.py, user 2026-10-17): raw = full three-term DoR; final = ClassicHCAS monotone spline through
ONE national set of knots per year. Here the same raw scores of the 2,353 SBAPP thicket plots (bioregion 20 model,
2022 embeddings, every reference within 3 km of a plot excluded) are calibrated with knots fitted per type:

  NAT        deployed national knots (results/v8_final_calibration_2022.json)
  B20        one curve for bioregion 20 (all four knots from its national sample points)
  EFG        per thicket group (Arid / Mesic / Valley), all four knots from the group's points
  EFG_nat    per group, natural knot only (x3 = median stable naturals); x1, x2, x4 national
  VT         per VegMap L5 vegetation type, all four knots; fallback to its EFG curve when the type has
             fewer than MIN_N stable naturals or MIN_N converted points
  VT_nat     per vegetation type, natural knot only (same fallback)

National sample points (bioregion 20) and plots get their VegMap L5 type by point-in-polygon. Converted points
sit in the type's historical extent, so a type's "converted" knot is the converted land of that type. A type's
EFG = the plot majority EFG of the type; types without plots get the EFG of the nearest plot.

A per-type monotone curve cannot change the ranking inside a type; it changes only how types line up against
each other. So the tests are POOLED (all types together): AUCs intact/severe, intact/moderate, moderate/severe,
rho3 and ordinal balanced accuracy with the cut points fitted out of fold, and how far apart the types' class
medians sit (spread of the intact / severe medians across types = cross-type comparability). Plot-level
bootstrap over 10 km blocks gives 95% intervals for the change against NAT.
Labels capture grazing condition only (see FINDINGS.md section 10).
Output: v8/results/thicket_type_calibration.json, thicket_type_calibration_plots.parquet
Run: pixi run python v8/38_thicket_type_calibration.py
"""
import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import deploy
import hcas_calib
import lib
from lib import EMB

YEAR, B, MIN_N, N_BOOT = 2022, 20, 30, 500
GDB = lib.HERE.parents[2] / "data" / "BioregionsSimple.gdb"
OUT = lib.HERE / "results"
t0 = time.time()

# ---------------------------------------------------------------- raw v8 for plots and bioregion-20 sample points
N = deploy.national(YEAR)
m = deploy.build(N, B, YEAR, oth_u=deploy.unit_rows(N[EMB].to_numpy(np.float32)))
P = pd.read_parquet(lib.HERE / "data" / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"] + EMB)
P = P[(P["set"] == "plot") & P[EMB].notna().all(1)].reset_index(drop=True)
P["dor"] = deploy.score_final(m, P[EMB].to_numpy(np.float32), P[["x", "y"]].to_numpy())
S = pd.read_parquet(OUT / f"v8_final_national_{YEAR}.parquet")
S = S.merge(pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "x", "y", "iav"]), on="pid")
crop = (S.role == "bad") & S.cultivated_test.astype(bool)
S["stable"] = False
for _, d in S.groupby("bioregion_id"):
    if crop[d.index].sum():
        cut = np.nanquantile(d.loc[crop[d.index], "iav"], deploy.CUT)
        S.loc[d.index[(d.role == "good") & (d.iav <= cut)], "stable"] = True
S20 = S[(S.bioregion_id == B) & S.dor.notna()].reset_index(drop=True)
print(f"scored {len(P)} plots, {len(S20)} b20 sample points ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- VegMap L5 types
xy_all = np.vstack([P[["x", "y"]].to_numpy(), S20[["x", "y"]].to_numpy()])
bb = (*(xy_all.min(0) - 5000), *(xy_all.max(0) + 5000))
V = gpd.read_file(GDB, layer="IEM_5_13_4_1_260326VegetationTypesL5", bbox=bb)[["T_MAPCODE", "T_Name", "geometry"]]


def vtype(df):
    g = gpd.GeoDataFrame(df[[]], geometry=gpd.points_from_xy(df.x, df.y), crs=V.crs)
    j = gpd.sjoin(g, V, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return j["T_MAPCODE"].fillna("NA").to_numpy(), j["T_Name"].fillna("NA").to_numpy()


P["vt"], P["vt_name"] = vtype(P)
S20["vt"], S20["vt_name"] = vtype(S20)
names = dict(zip(np.r_[P.vt, S20.vt], np.r_[P.vt_name, S20.vt_name]))
maj = P.groupby("vt").efg.agg(lambda s: s.value_counts().index[0])
_, nn = cKDTree(P[["x", "y"]].to_numpy()).query(S20[["x", "y"]].to_numpy())
S20["efg"] = S20.vt.map(maj).fillna(pd.Series(P.efg.to_numpy()[nn]))
P["efg_vt"] = P.vt.map(maj)
print(f"plots in {P.vt.nunique()} vegetation types; plot EFG agrees with its type's majority EFG for "
      f"{(P.efg == P.efg_vt).mean():.1%}", flush=True)

# ---------------------------------------------------------------- knots
NAT = json.loads((OUT / f"v8_final_calibration_{YEAR}.json").read_text())["x_values"]
conv, stab = S20.role == "bad", S20.stable


def knots(sel, nat_only=False):
    """Four knots from sample points `sel`; None if too few anchors or not increasing."""
    if (sel & stab).sum() < MIN_N or (not nat_only and (sel & conv).sum() < MIN_N):
        return None
    d = S20.dor[sel]
    x3 = float(S20.dor[sel & stab].median())
    x = list(NAT[:2]) + [x3, NAT[3]] if nat_only else \
        [float(d.quantile(0.001)), float(S20.dor[sel & conv].median()), x3, float(d.quantile(0.999))]
    return x if np.all(np.diff(x) > 0) else None


def calib(dor, x):
    return hcas_calib.calibrate(dor, x, hcas_calib.Y_DEFAULT)


ones = np.ones(len(S20), bool)
curves = {"NAT": {"all": NAT}, "B20": {"all": knots(ones)}}
for nm, nat_only in (("EFG", False), ("EFG_nat", True)):
    curves[nm] = {g: knots((S20.efg == g).to_numpy(), nat_only) for g in sorted(P.efg.unique())}
for nm, nat_only, fb in (("VT", False, "EFG"), ("VT_nat", True, "EFG_nat")):
    curves[nm] = {v: knots((S20.vt == v).to_numpy(), nat_only) for v in sorted(P.vt.unique())}
    curves[nm + "_fallback"] = fb

out = {}
for nm in ("NAT", "B20"):
    P[nm] = calib(P.dor, curves[nm]["all"])
for nm in ("EFG", "EFG_nat"):
    P[nm] = np.nan
    for g, x in curves[nm].items():
        i = P.efg == g
        P.loc[i, nm] = calib(P.dor[i], x if x is not None else NAT)
for nm in ("VT", "VT_nat"):
    fb = curves[nm + "_fallback"]
    P[nm] = np.nan
    for v, x in curves[nm].items():
        i = P.vt == v
        if x is not None:
            P.loc[i, nm] = calib(P.dor[i], x)
        else:
            P.loc[i, nm] = P.loc[i, fb]
VARS = ["NAT", "B20", "EFG", "EFG_nat", "VT", "VT_nat"]

# ---------------------------------------------------------------- metrics
cls, xy = P.cls.to_numpy(), P[["x", "y"]].to_numpy()
fold = lib.Data().folds().fold
blk = pd.factorize(pd.Series(list(zip((P.x // 10_000).astype(int), (P.y // 10_000).astype(int)))))[0]


def pooled(v, idx=None):
    idx = np.arange(len(P)) if idx is None else idx
    r = lib.metrics(cls[idx], np.asarray(v)[idx])
    return {k: r[k] for k in ("auc_is", "auc_im", "auc_ms", "rho3")}


def spread(v):
    med = pd.DataFrame({"g": P.vt, "c": cls, "v": v}).groupby(["g", "c"]).v.median().unstack()
    big = P.vt.value_counts()
    med = med.loc[big[big >= 60].index]
    return {f"sd_med_{c}": float(med[c].std()) for c in lib.CLS}


res = {"n_plots": len(P), "curves": curves, "pooled": {}, "boot_delta_vs_NAT": {}, "within_efg": {}, "by_type": []}
for nm in VARS:
    v = P[nm].to_numpy()
    res["pooled"][nm] = {**pooled(v), "bacc3": lib.ordinal_bacc(cls, v, fold, xy=xy), **spread(v)}
    res["within_efg"][nm] = {g: pooled(v, np.flatnonzero(P.efg == g)) for g in sorted(P.efg.unique())}
rng = np.random.default_rng(lib.SEED)
ub = np.unique(blk)
bs = {nm: [] for nm in VARS[1:]}
for _ in range(N_BOOT):
    pick = rng.choice(ub, len(ub))
    idx = np.concatenate([np.flatnonzero(blk == b) for b in pick])
    base = pooled(P.NAT.to_numpy(), idx)
    for nm in VARS[1:]:
        r = pooled(P[nm].to_numpy(), idx)
        bs[nm].append([r[k] - base[k] for k in ("auc_is", "auc_im", "auc_ms", "rho3")])
for nm, a in bs.items():
    a = np.array(a)
    res["boot_delta_vs_NAT"][nm] = {k: [float(np.nanpercentile(a[:, j], 2.5)), float(np.nanmedian(a[:, j])),
                                        float(np.nanpercentile(a[:, j], 97.5))]
                                    for j, k in enumerate(("auc_is", "auc_im", "auc_ms", "rho3"))}
for v, g in P.groupby("vt"):
    sv = S20.vt == v
    row = {"vt": v, "name": names.get(v, ""), "efg": maj.get(v, ""), "n_plots": len(g),
           **{f"n_{c}": int((g.cls == c).sum()) for c in lib.CLS},
           "n_sample": int(sv.sum()), "n_stable": int((sv & stab).sum()), "n_conv": int((sv & conv).sum()),
           "med_raw_stable": float(S20.dor[sv & stab].median()) if (sv & stab).any() else None,
           "med_raw_conv": float(S20.dor[sv & conv].median()) if (sv & conv).any() else None}
    for nm in ("dor", "NAT", "VT"):
        for c in lib.CLS:
            row[f"med_{nm}_{c}"] = float(g.loc[g.cls == c, nm].median()) if (g.cls == c).any() else None
    row.update({f"{k}_within": x for k, x in pooled(P.dor.to_numpy(), np.flatnonzero(P.vt == v)).items()})
    res["by_type"].append(row)

P.drop(columns=EMB).to_parquet(OUT / "thicket_type_calibration_plots.parquet", index=False)
(OUT / "thicket_type_calibration.json").write_text(json.dumps(res, indent=1, default=float))
pd.set_option("display.width", 250)
print(pd.DataFrame(res["pooled"]).T.round(3).to_string())
for nm, d in res["boot_delta_vs_NAT"].items():
    print(nm, {k: [round(x, 3) for x in v] for k, v in d.items()})
print(pd.DataFrame(res["by_type"]).round(3).to_string())
print(f"done in {time.time() - t0:.0f}s")
