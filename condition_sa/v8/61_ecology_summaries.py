"""Ecological summaries for the Discussion (user, 2026-10-25): which bioregions do well or badly, whether the
trend-condition pattern is the same in every biome, and why invaded candidates are not more often degraded.

Same population, scope and reported bioregions as 57_hybrid_scope.py, 2022 unless stated. The class is the
REPORTED scope, deploy.REPORT_SCOPE (2026-11-12, user: the bioregion class "bio"; before that the hybrid "hyb" =
local score where the pixel has one, else bioregion, which V8_REPORT_SCOPE=hyb restores). No scores are recomputed.
  1. Per reported bioregion: scored area, trajectory shares, class shares, the restoration-relevant areas
     (positive-trend x near-natural / severely degraded, no trend x severely degraded) and 2022->2025 persistence.
  2. Per biome: class shares of each trajectory group (is the weak trend-condition link universal?).
  3. Invaded candidates: class shares by NIAPS density in the 3 x 3 window (niaps_frac3) and which contrast
     pool set the DoR (the lowest sub-score), against positive-trend land.
Output: results/ecology_summaries.json, results/ecology_bioregions.csv. Run: pixi run python v8/61_ecology_summaries.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import deploy
import lib

RS = deploy.REPORT_SCOPE      # reported class scope (bio since 2026-11-12; hyb = sensitivity)
R = lib.HERE / "results"
HA = 0.09
_s = importlib.util.spec_from_file_location("hs", lib.HERE / "57_hybrid_scope.py")
hs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hs)
CLS = hs.CLS
POS = ("GPP and height", "GPP only", "height only")


def load():
    pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "niaps_frac3", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    tr = pd.read_parquet(R / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class"])
    d = pts.merge(tr, on=["lon5", "lat5"], how="inner").drop(columns=["lon5", "lat5"])
    del pts, tr
    d = d[d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()]
    sc = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]
    m = ["m_good_bio", "m_conv_bio", "m_adj", "m_niaps", "m_good_loc", "m_conv_loc"]
    thr = {y: json.loads((R / f"v8_local_thresholds_{y}.json").read_text()) for y in (2022, 2025)}
    for y in (2022, 2025):
        s = hs.read_px(f"v8_local/{y}_*.parquet", ["pid", "bioregion_id"] + sc + (m if y == 2022 else []))
        if y == 2025:
            s = s.drop(columns="bioregion_id")
        s = s.rename(columns={c: f"{c}_{y}" for c in sc})
        d = d.merge(s, on="pid", how="inner")
    for y in (2022, 2025):
        d = hs.add_hybrid(d, thr[y], f"_{y}")
    g = d.traj_class.astype(int).map(hs.GROUPS)
    g[d.traj_class.isin([1, 2, 3]) & (d.niaps == 1)] = "invaded candidate"
    d["group"] = g
    d["pos"] = d.traj_class.isin([1, 2, 3]) & (d.niaps == 0)
    d["biome"] = d.bioregion_id.astype(int).map(hs.pc.BIOME).fillna("other")
    d["reported"] = ~d.bioregion_id.isin(hs.SKIP)
    # which contrast pool set the 2022 DoR (sub-score = m_con / (m_ref + m_con); the lowest one is the DoR)
    loc = d.use_loc_2022.to_numpy() if RS == "hyb" else np.full(len(d), RS == "loc")   # sub-scores of the reported scope
    mg = np.where(loc, d.m_good_loc, d.m_good_bio)
    mc = np.where(loc, d.m_conv_loc, d.m_conv_bio)
    subs = np.c_[mc / (mg + mc), d.m_adj / (mg + d.m_adj), d.m_niaps / (mg + d.m_niaps)]
    subs = np.where(np.isfinite(subs), subs, np.inf)
    d["setter"] = np.array(["converted", "adjacent bioregion", "invaded"])[np.argmin(subs, axis=1)]
    return d


def shares(c):
    return hs.shares(c)


def main():
    d = load()
    rep = d[d.reported]
    names = pd.read_csv(lib.HERE.parent / "national" / "data" / "summary_bioregion.csv", usecols=[0, 1])
    names = dict(zip(names.bioregion_id.astype(int), names.bioregion.str.replace(" Bioregion", "", regex=False)))
    rows = []
    for b, x in rep.groupby("bioregion_id"):
        c22, c25 = x.cls_rep_2022, x.cls_rep_2025
        ok = c22 != "no_data"
        p = x.pos & ok
        nn22 = (c22 == "good") & (c25 != "no_data")
        sd22 = (c22 == "poor") & (c25 != "no_data")
        rows.append({
            "bioregion_id": int(b), "bioregion": names.get(int(b), str(b)), "biome": x.biome.iloc[0],
            "scored_kha": ok.sum() * HA / 1e3,
            "pct_positive_trend": 100 * p.sum() / ok.sum(),
            "pct_decline": 100 * ((x.group == "degrading") & ok).sum() / ok.sum(),
            "pct_invaded_of_candidates": 100 * ((x.group == "invaded candidate") & ok).sum()
            / max(1, (x.traj_class.isin([1, 2, 3]) & ok).sum()),
            "pct_near_natural": 100 * (c22 == "good").sum() / ok.sum(),
            "pct_indeterminate": 100 * (c22 == "indistinguishable").sum() / ok.sum(),
            "pct_severely_degraded": 100 * (c22 == "poor").sum() / ok.sum(),
            "pos_near_natural_kha": (p & (c22 == "good")).sum() * HA / 1e3,
            "pos_severe_kha": (p & (c22 == "poor")).sum() * HA / 1e3,
            "pos_pct_near_natural": 100 * (p & (c22 == "good")).sum() / max(1, p.sum()),
            "pos_pct_severe": 100 * (p & (c22 == "poor")).sum() / max(1, p.sum()),
            "notrend_severe_kha": (((x.group == "stable") & (c22 == "poor")).sum()) * HA / 1e3,
            "persist_near_natural_pct": 100 * (nn22 & (c25 == "good")).sum() / max(1, nn22.sum()),
            "persist_severe_pct": 100 * (sd22 & (c25 == "poor")).sum() / max(1, sd22.sum()),
            "pct_local_refs": 100 * x.use_loc_2022[ok].mean(),   # local-ring coverage (a hybrid-scope diagnostic)
        })
    tab = pd.DataFrame(rows).sort_values("pct_near_natural", ascending=False).round(1)
    tab.to_csv(R / "ecology_bioregions.csv", index=False)

    out = {"biome_by_group_2022": {}, "invaded": {}}
    for bm, x in rep.groupby("biome"):
        o = {grp: shares(x.loc[x.group == grp, "cls_rep_2022"]) for grp in hs.ORDER}
        o["positive-trend land"] = shares(x.loc[x.pos, "cls_rep_2022"])
        out["biome_by_group_2022"][bm] = o
    inv = rep[rep.group == "invaded candidate"]
    pos = rep[rep.pos]
    out["invaded"]["by_niaps_frac3"] = {
        "core (9/9 cells invaded)": shares(inv.loc[inv.niaps_frac3 >= 0.999, "cls_rep_2022"]),
        "partial (<9/9)": shares(inv.loc[inv.niaps_frac3 < 0.999, "cls_rep_2022"]),
        "share_core": round(float((inv.niaps_frac3 >= 0.999).mean()), 4)}
    out["invaded"]["setter_share"] = {
        "invaded candidate": inv.setter.value_counts(normalize=True).round(4).to_dict(),
        "positive-trend land": pos.setter.value_counts(normalize=True).round(4).to_dict()}
    out["invaded"]["by_setter"] = {s: shares(inv.loc[inv.setter == s, "cls_rep_2022"]) for s in inv.setter.unique()}
    out["invaded"]["biome_share"] = inv.biome.value_counts(normalize=True).round(3).to_dict()
    out["invaded"]["by_biome"] = {bm: shares(x.cls_rep_2022) for bm, x in inv.groupby("biome") if len(x) > 1000}
    out["positive_by_biome"] = {bm: shares(x.cls_rep_2022) for bm, x in pos.groupby("biome")}
    (R / "ecology_summaries.json").write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(tab.to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
