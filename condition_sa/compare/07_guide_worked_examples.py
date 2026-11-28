#!/usr/bin/env python
"""The recovery guide's worked examples (recovery_assessment_guide_ZV.docx) vs the new method.

The guide's example pixels (Pixel A -32.16/26.62, B -27.49/28.20, C -30.67/26.70,
single pixel -25.90/28.97) all lie outside this pilot's AOI, so the new
pipeline has no score for them. Instead, every existing-method point inside an
abandoned-field stand is matched to the guide example whose six-metric profile
(A/B/C percentiles, GPP and SVH sides) it is closest to, and the new pipeline's
results are reported for:

  * the 3 closest in-AOI analogues of each example (distinct stands), and
  * every point, grouped by which example's profile it is nearest to.

Also compares the guide's Highveld (ecoregion 81) batch statistics with the
same statistics in this AOI and with the new method's summary.

Output: compare/results_07_guide_examples.json
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from common import OUT_DATA, ROOT, load_baseline_with_mapping

HERE = ROOT / "compare"
PCTL = ["a_gpp_pctl", "a_svh_pctl", "b_gpp_pctl", "b_svh_pctl", "c_eco_pctl", "c_local_pctl"]
# recovery_assessment_guide_ZV.docx, "Worked Example: Three Contrasting Pixels"
GUIDE = {
    "A": {"label": "Moderate recovery", "score": 53.6, "lat": -32.163, "lon": 26.624,
          "pctl": [91.0, 79.7, 84.9, 79.3, 30.8, 16.3],
          "raw": {"gpp": 1317, "svh": 14.8, "b_gpp_ratio": 1.26, "b_svh_ratio": 1.14,
                  "c_eco_sim": 0.808, "c_local_sim": 0.831}},
    "B": {"label": "Advanced recovery", "score": 82.2, "lat": -27.485, "lon": 28.202,
          "pctl": [98.0, 99.2, 90.5, 99.5, 83.8, 51.3],
          "raw": {"gpp": 1757, "svh": 39.0, "b_gpp_ratio": 1.37, "b_svh_ratio": 3.65,
                  "c_eco_sim": 0.743, "c_local_sim": 0.801}},
    "C": {"label": "Early or limited recovery", "score": 24.1, "lat": -30.672, "lon": 26.698,
          "pctl": [50.8, 41.9, 55.8, 1.9, 20.2, 1.0],
          "raw": {"gpp": 918, "svh": 10.6, "b_gpp_ratio": 1.00, "b_svh_ratio": 0.69,
                  "c_eco_sim": 0.830, "c_local_sim": 0.752}},
}
GUIDE_BATCH = {  # Highveld Grasslands (ecoregion 81), 317,811 recovering pixels
    "a_gpp_pctl": (90.9, 94.7, 11.6), "a_svh_pctl": (86.3, 88.7, 12.0),
    "b_gpp_pctl": (72.5, 77.0, 19.3), "b_svh_pctl": (74.8, 80.1, 23.4),
    "c_eco_pctl": (28.5, 25.0, 18.5), "c_local_pctl": (17.6, 15.0, 16.7),
    "recovery_score": (52.1, 51.9, 9.5),
}
YEARS = list(range(2017, 2026))


def main() -> None:
    base = load_baseline_with_mapping().dropna(subset=["recovery_score"])
    match = pd.read_parquet(HERE / "existing_new_pixel_match.parquet")
    k = ["stand_id", "lat_r", "lon_r"]
    base = base.assign(lat_r=base["latitude"].round(5), lon_r=base["longitude"].round(5))
    match = match.assign(lat_r=match["latitude"].round(5), lon_r=match["longitude"].round(5))
    pts = base.merge(match[k + ["nearest_pixel_id", "nearest_dist_m"]], on=k, how="inner")
    assert len(pts) == len(base), (len(pts), len(base))

    # nearest guide profile for every point (Euclidean over the six percentiles)
    P = pts[PCTL].to_numpy(float)
    G = np.array([GUIDE[e]["pctl"] for e in "ABC"])
    D = np.sqrt(((P[:, None, :] - G[None]) ** 2).mean(axis=2))  # RMS percentile gap
    pts["nearest_example"] = np.array(list("ABC"))[D.argmin(1)]
    for i, e in enumerate("ABC"):
        pts[f"gap_{e}"] = D[:, i]

    # new results for the matched 10 m pixels, all years
    con = duckdb.connect()
    con.register("ids", pd.DataFrame({"pixel_id": pts["nearest_pixel_id"].unique()}))
    pc = con.execute(f"""
        select p.pixel_id, 'sa_stands:' || '' as _, p.poly_id, p.year,
               avg(p.dor_local) dor_local, avg(p.dor_global) dor_global
        from read_parquet('{(OUT_DATA / "pixel_condition.parquet").as_posix()}') p
        join ids using (pixel_id)
        where p.ref_role = 'unlabelled'
        group by 1, 2, 3, 4""").df().drop(columns="_")
    pc["stand_id"] = pc["poly_id"].str.split(":", n=1).str[-1]
    wide = pc.pivot_table(index=["pixel_id", "stand_id"], columns="year",
                          values=["dor_local", "dor_global"])
    wide.columns = [f"{v}_{y}" for v, y in wide.columns]
    wide = wide.reset_index().rename(columns={"pixel_id": "nearest_pixel_id"})
    pts = pts.merge(wide, on=["nearest_pixel_id", "stand_id"], how="left")

    # the natural reference distribution of pixel DoR in 2022 (survey year)
    ref = con.execute(f"""
        select dor_local, dor_global from read_parquet('{(OUT_DATA / "pixel_condition.parquet").as_posix()}')
        where ref_role = 'good' and year = 2022""").df()
    bad = con.execute(f"""
        select dor_local, dor_global from read_parquet('{(OUT_DATA / "pixel_condition.parquet").as_posix()}')
        where ref_role = 'bad' and year = 2022""").df()
    for s in ("local", "global"):
        r = np.sort(ref[f"dor_{s}"].dropna().to_numpy())
        pts[f"dor_{s}_2022_nat_pctl"] = 100 * np.searchsorted(r, pts[f"dor_{s}_2022"].to_numpy(),
                                                            side="right") / len(r)

    tp = pd.read_parquet(OUT_DATA / "trajectory_pixels.parquet",
                         columns=["pixel_id", "sen_slope", "mk_p", "trajectory"])
    pts = pts.merge(tp.rename(columns={"pixel_id": "nearest_pixel_id",
                                       "trajectory": "new_pixel_trajectory",
                                       "sen_slope": "new_sen_slope", "mk_p": "new_mk_p"}),
                    on="nearest_pixel_id", how="left")
    cond = pd.read_parquet(OUT_DATA / "condition.parquet")
    cond["stand_id"] = cond["poly_id"].str.split(":", n=1).str[-1]
    thr = json.loads((OUT_DATA / "threshold.json").read_text())
    for y in (2022, 2025):
        c = cond[cond["year"] == y].set_index("stand_id")
        for s in ("local", "global"):
            pts[f"stand_{s}_{y}"] = pts["stand_id"].map(c[f"condition_{s}"])
            pts[f"stand_dor_{s}_{y}"] = pts["stand_id"].map(c[f"dor_{s}"])
            pts[f"pix_thr_{s}"] = pts["stand_id"].map(c[f"threshold_{s}"])
    traj = pd.read_parquet(OUT_DATA / "trajectory.parquet", columns=["poly_id", "trajectory"])
    traj["stand_id"] = traj["poly_id"].str.split(":", n=1).str[-1]
    pts["new_stand_trajectory"] = pts["stand_id"].map(traj.set_index("stand_id")["trajectory"])

    out = {"n_points": int(len(pts)), "n_stands": int(pts["stand_id"].nunique()),
           "thresholds": {s: thr[s]["threshold"] for s in ("local", "global")},
           "nat_ref_dor_2022": {s: {q: float(ref[f"dor_{s}"].quantile(q / 100)) for q in (10, 25, 50, 75, 90)}
                                for s in ("local", "global")},
           "bad_ref_dor_2022": {s: {q: float(bad[f"dor_{s}"].quantile(q / 100)) for q in (10, 25, 50, 75, 90)}
                                for s in ("local", "global")},
           "examples": {}, "archetypes": {}, "batch": {}}

    keep = (["stand_id", "latitude", "longitude", "sanlc_2022", "recovery_score", *PCTL,
             "b_gpp_ratio", "b_svh_ratio", "c_eco_sim", "c_local_sim", "gpp_slope", "svh_slope",
             "trajectory_class_label", "nearest_dist_m",
             *[f"dor_local_{y}" for y in YEARS], *[f"dor_global_{y}" for y in YEARS],
             "dor_local_2022_nat_pctl", "dor_global_2022_nat_pctl",
             "new_pixel_trajectory", "new_sen_slope", "new_mk_p", "new_stand_trajectory",
             "stand_local_2022", "stand_global_2022", "stand_local_2025", "stand_global_2025",
             "stand_dor_local_2022", "stand_dor_global_2022", "pix_thr_local", "pix_thr_global"])
    for e in "ABC":
        cand = pts.dropna(subset=["dor_local_2022"]).sort_values(f"gap_{e}")
        cand = cand.drop_duplicates("stand_id").head(3)
        rows = []
        for _, r in cand.iterrows():
            d = {c: (None if pd.isna(r[c]) else (float(r[c]) if isinstance(r[c], (float, np.floating, int, np.integer)) else str(r[c])))
                 for c in keep}
            d["profile_gap_rms"] = float(r[f"gap_{e}"])
            rows.append(d)
        out["examples"][e] = {"guide": GUIDE[e], "analogues": rows}

    for e in "ABC":
        g = pts[pts["nearest_example"] == e]
        a = {"n_points": int(len(g)), "share": float(len(g) / len(pts)),
             "median_gap": float(g[f"gap_{e}"].median()),
             "old": {c: float(g[c].median()) for c in [*PCTL, "recovery_score", "gpp_slope", "svh_slope"]},
             "old_traj_recovering_share": float((g["trajectory_class_label"].astype(str).str.contains("ecover")).mean())}
        for s in ("local", "global"):
            a[f"dor_{s}_2022_median"] = float(g[f"dor_{s}_2022"].median())
            a[f"dor_{s}_2025_median"] = float(g[f"dor_{s}_2025"].median())
            a[f"dor_{s}_2022_nat_pctl_median"] = float(g[f"dor_{s}_2022_nat_pctl"].median())
            a[f"below_thr_{s}_2022"] = float((g[f"dor_{s}_2022"] < g[f"pix_thr_{s}"]).mean())
            a[f"stand_class_{s}_2022"] = g[f"stand_{s}_2022"].value_counts(normalize=True).round(4).to_dict()
        a["new_pixel_trajectory"] = g["new_pixel_trajectory"].value_counts(normalize=True).round(4).to_dict()
        out["archetypes"][e] = a
    # does the old score order the new one? by old recovery_score quintile
    pts["rs_q"] = pd.qcut(pts["recovery_score"], 5, labels=[f"Q{i}" for i in range(1, 6)])
    out["by_old_score_quintile"] = {
        str(q): {"recovery_score_range": [float(g["recovery_score"].min()), float(g["recovery_score"].max())],
                 "dor_local_2022_median": float(g["dor_local_2022"].median()),
                 "dor_global_2022_median": float(g["dor_global_2022"].median()),
                 "dor_local_2022_nat_pctl_median": float(g["dor_local_2022_nat_pctl"].median()),
                 "below_thr_local_2022": float((g["dor_local_2022"] < g["pix_thr_local"]).mean())}
        for q, g in pts.groupby("rs_q", observed=True)}

    for c, (m, md, sd) in GUIDE_BATCH.items():
        out["batch"][c] = {"highveld_guide": {"mean": m, "median": md, "sd": sd},
                           "aoi_existing": {"mean": float(pts[c].mean()), "median": float(pts[c].median()),
                                            "sd": float(pts[c].std())}}
    out["batch"]["new"] = {s: {"dor_2022_median": float(pts[f"dor_{s}_2022"].median()),
                               "dor_2022_nat_pctl_median": float(pts[f"dor_{s}_2022_nat_pctl"].median()),
                               "below_thr_2022": float((pts[f"dor_{s}_2022"] < pts[f"pix_thr_{s}"]).mean())}
                           for s in ("local", "global")}
    (HERE / "results_07_guide_examples.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("n_points", "n_stands", "thresholds", "archetypes",
                                          "by_old_score_quintile", "batch")}, indent=1, default=str))
    for e in "ABC":
        for r in out["examples"][e]["analogues"]:
            print(e, r["stand_id"], round(r["profile_gap_rms"], 1), round(r["recovery_score"], 1),
                  [round(r[c], 0) for c in PCTL], "dor22", round(r["dor_local_2022"], 3),
                  round(r["dor_global_2022"], 3), "natp", round(r["dor_local_2022_nat_pctl"], 0),
                  r["new_pixel_trajectory"], r["stand_local_2022"], r["stand_local_2025"], r["sanlc_2022"])


if __name__ == "__main__":
    main()
