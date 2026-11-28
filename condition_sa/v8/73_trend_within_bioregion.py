"""Is the weak trend-condition link a biome-mix artefact? (user, 2026-11-07; Reviewer 2: pooled 30% vs 21%.)

Same population, reported class (2022; scope deploy.REPORT_SCOPE: bioregion since 2026-11-12, user; before that the
hybrid "local else bioregion", V8_REPORT_SCOPE=hyb restores it) and reported bioregions as 57_ / 61_. No scores are
recomputed. Per reported bioregion: near-natural and severely degraded share of positive-trend land and of no-trend
land. Summaries:
  - number of bioregions where positive-trend land has the higher near-natural share;
  - pooled shares, and no-trend land standardised to the bioregion mix of positive-trend land (direct
    standardisation: each bioregion's no-trend shares weighted by its positive-trend area);
  - median within-bioregion difference (percentage points), bioregions with >= 1 kha of each group.
Output: results/trend_within_bioregion.json. Run: pixi run python v8/73_trend_within_bioregion.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import lib

R = lib.HERE / "results"
HA = 0.09
_s = importlib.util.spec_from_file_location("hs", lib.HERE / "57_hybrid_scope.py")
hs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(hs)


def load():
    pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    tr = pd.read_parquet(R / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class"])
    d = pts.merge(tr, on=["lon5", "lat5"], how="inner").drop(columns=["lon5", "lat5", "lon", "lat"])
    del pts, tr
    d = d[d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()]
    sc = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]
    s = hs.read_px("v8_local/2022_*.parquet", ["pid", "bioregion_id"] + sc)
    d = d.merge(s, on="pid", how="inner")
    d = hs.add_hybrid(d, json.loads((R / "v8_local_thresholds_2022.json").read_text()))
    g = d.traj_class.astype(int).map(hs.GROUPS)
    d["pos"] = d.traj_class.isin([1, 2, 3]) & (d.niaps == 0)
    d["notrend"] = g == "stable"
    d = d[~d.bioregion_id.isin(hs.SKIP) & (d.cls_rep != "no_data")]
    return d


def main():
    d = load()
    rows = []
    for b, x in d.groupby("bioregion_id"):
        p, n = x[x.pos], x[x.notrend]
        rows.append({"bioregion_id": int(b), "biome": hs.pc.BIOME.get(int(b), "other"),
                     "pos_kha": len(p) * HA / 1e3, "notrend_kha": len(n) * HA / 1e3,
                     "pos_nn": (p.cls_rep == "good").mean() if len(p) else np.nan,
                     "pos_sd": (p.cls_rep == "poor").mean() if len(p) else np.nan,
                     "nt_nn": (n.cls_rep == "good").mean() if len(n) else np.nan,
                     "nt_sd": (n.cls_rep == "poor").mean() if len(n) else np.nan})
    T = pd.DataFrame(rows)
    ok = (T.pos_kha >= 1) & (T.notrend_kha >= 1)
    U = T[ok]
    w = U.pos_kha / U.pos_kha.sum()
    out = {
        "n_bioregions_compared": int(ok.sum()),
        "pos_higher_nn": int((U.pos_nn > U.nt_nn).sum()),
        "pos_lower_sd": int((U.pos_sd < U.nt_sd).sum()),
        "pooled": {"pos_nn": round(float((d[d.pos].cls_rep == "good").mean()), 4),
                   "notrend_nn": round(float((d[d.notrend].cls_rep == "good").mean()), 4),
                   "pos_sd": round(float((d[d.pos].cls_rep == "poor").mean()), 4),
                   "notrend_sd": round(float((d[d.notrend].cls_rep == "poor").mean()), 4)},
        "notrend_standardised_to_pos_mix": {"nn": round(float((w * U.nt_nn).sum()), 4),
                                            "sd": round(float((w * U.nt_sd).sum()), 4),
                                            "pos_nn_same_bioregions": round(float((w * U.pos_nn).sum()), 4),
                                            "pos_sd_same_bioregions": round(float((w * U.pos_sd).sum()), 4)},
        "median_diff_pp": {"nn": round(float((U.pos_nn - U.nt_nn).median() * 100), 1),
                           "sd": round(float((U.pos_sd - U.nt_sd).median() * 100), 1)},
        "weighted_mean_diff_pp": {"nn": round(float((w * (U.pos_nn - U.nt_nn)).sum() * 100), 1),
                                  "sd": round(float((w * (U.pos_sd - U.nt_sd)).sum() * 100), 1)},
        "by_bioregion": T.round(4).to_dict(orient="records")}
    (R / "trend_within_bioregion.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "by_bioregion"}, indent=1))
    print(T.round(3).to_string())


if __name__ == "__main__":
    main()
