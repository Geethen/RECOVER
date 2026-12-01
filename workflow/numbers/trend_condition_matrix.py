"""Trajectory x condition matrix: the GPP + height trajectory (2000-2022) crossed with the condition class.

The trajectory is the vegetation trend class (GPP and height trends); the condition class comes from the degree of
regeneration (DoR; scoring/score_oldfields.py) in 2022 and 2025, local and bioregion scopes.

Population: abandoned pixels that SANLC 2022 still maps as natural / secondary natural (1, 2), with a trajectory
class, in reported bioregions (not scorer.SKIP). Pixel area 30 m x 30 m = 0.09 ha.
Groups: recovery candidates = both up (1), GPP only (2), height only (3); NIAPS-invaded candidates are moved to their
own group; stable (4); degrading (5-7, any significant decline).

Inputs: data/extracted/aef/abandoned/points.parquet, results/trajectory_gpp_svh.parquet, results/oldfield_scores/,
        results/oldfield_scores_thresholds_<year>.json, data/points/ national sample tables
Outputs: results/trend_condition_matrix.json (areas and shares), results/trend_condition_matrix_bioregion.parquet,
         results/trend_condition_transitions.json (2022 -> 2025 class changes, with the national sample as the null)
Run: pixi run python workflow/numbers/trend_condition_matrix.py
"""
import glob
import json

import numpy as np
import pandas as pd

import paths
import scorer
import shared

HA = 0.09
GROUPS = {1: "both up", 2: "GPP only", 3: "height only", 4: "stable", 5: "degrading", 6: "degrading",
          7: "degrading"}
ORDER = ["both up", "GPP only", "height only", "invaded candidate", "stable", "degrading"]
CLS = ["good", "indistinguishable", "poor", "no_data"]


def load():
    pts = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts["lon"], 5), np.round(pts["lat"], 5)
    tr = pd.read_parquet(paths.RESULTS / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5", "traj_class"])
    d = pts.drop(columns=["lon", "lat"]).merge(tr, on=["lon5", "lat5"], how="left").drop(columns=["lon5", "lat5"])
    for y in (2022, 2025):
        cols = ["pid", "cls_loc", "cls_bio", "cindex_loc", "cindex_bio", "dor_loc", "dor_bio"]
        if y == 2022:
            cols = cols[:1] + ["bioregion_id", "r_km"] + cols[1:]
        s = pd.concat([pd.read_parquet(f, columns=cols) for f in glob.glob(str(paths.RESULTS / "oldfield_scores" /
                                                                               f"{y}_*.parquet")) if "tmp" not in f])
        s = s.rename(columns={c: f"{c}_{y}" for c in cols if c not in ("pid", "bioregion_id", "r_km")})
        d = d.merge(s, on="pid", how="inner")
    return d


def main():
    d = load()
    d = d[~d.bioregion_id.isin(list(scorer.SKIP)) & d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()].copy()
    g = d.traj_class.astype(int).map(GROUPS)
    cand = d.traj_class.isin([1, 2, 3]) & (d.niaps == 1)
    g[cand] = "invaded candidate"
    d["group"] = pd.Categorical(g, categories=ORDER)
    out = {"population": "abandoned pixels, SANLC 2022 natural/secondary natural, trajectory class, reported "
                         "bioregions", "n_pixels": int(len(d)), "area_Mha": float(len(d) * HA / 1e6),
           "local_coverage": float(d.r_km.notna().mean()), "group_share": {}, "matrix": {}}
    out["group_share"] = (d.group.value_counts(normalize=True).reindex(ORDER)).round(4).to_dict()
    out["invaded_share_of_candidates"] = {
        k: float((d.traj_class.isin(v) & (d.niaps == 1)).sum() / d.traj_class.isin(v).sum())
        for k, v in {"both up": [1], "GPP only": [2], "height only": [3]}.items()}
    rows = []
    for y in (2022, 2025):
        for sc in ("loc", "bio"):
            c = d[f"cls_{sc}_{y}"].astype(str)
            sub = d[c != "no_data"]
            t = pd.crosstab(sub.group, c[c != "no_data"]).reindex(index=ORDER, columns=CLS[:3], fill_value=0)
            out["matrix"][f"{sc}_{y}"] = {
                "area_kha": (t * HA / 1e3).round(1).to_dict(orient="index"),
                "row_share": t.div(t.sum(1), axis=0).round(4).to_dict(orient="index"),
                "all_share": (t.sum(0) / t.values.sum()).round(4).to_dict(),
                "n_scored": int(len(sub))}
            for (b, grp), s in sub.groupby(["bioregion_id", "group"], observed=True)[f"cls_{sc}_{y}"]:
                vc = s.astype(str).value_counts()
                rows.append({"year": y, "scope": sc, "bioregion_id": int(b), "group": grp, "n": int(len(s)),
                             **{k: int(vc.get(k, 0)) for k in CLS[:3]}})
    pd.DataFrame(rows).to_parquet(paths.RESULTS / "trend_condition_matrix_bioregion.parquet", index=False)
    # local vs bioregion agreement (same pixels, both scored)
    agree = {}
    for y in (2022, 2025):
        a, b = d[f"cls_loc_{y}"].astype(str), d[f"cls_bio_{y}"].astype(str)
        k = (a != "no_data") & (b != "no_data")
        agree[y] = {"n": int(k.sum()), "same_class": float((a[k] == b[k]).mean()),
                    "crosstab": pd.crosstab(a[k], b[k]).to_dict(),
                    "spearman_cindex": float(d.loc[k, [f"cindex_loc_{y}", f"cindex_bio_{y}"]].corr("spearman").iloc[0, 1])}
    out["local_vs_bioregion"] = agree
    (paths.RESULTS / "trend_condition_matrix.json").write_text(json.dumps(out, indent=1, default=str))

    # transitions 2022 -> 2025, abandoned groups vs national stable untransformed points (null)
    tr = {}
    for sc in ("loc", "bio"):
        a, b = d[f"cls_{sc}_2022"].astype(str), d[f"cls_{sc}_2025"].astype(str)
        k = (a != "no_data") & (b != "no_data")
        tr[sc] = {grp: pd.crosstab(a[k & (d.group == grp)], b[k & (d.group == grp)], normalize="index").round(4).to_dict(orient="index")
                  for grp in ORDER}       # {2022 class: {2025 class: share}}
    nat = {}
    for y in (2022, 2025):
        C = pd.read_parquet(paths.RESULTS / f"oldfield_scores_national_{y}.parquet")
        C = C[C.reported]
        thr = json.loads((paths.RESULTS / f"oldfield_scores_thresholds_{y}.json").read_text())
        for sc in ("loc", "bio"):
            t = C.bioregion_id.map(lambda x: thr.get(str(int(x)), {}).get(sc, np.nan)).to_numpy(float)
            lo, hi = C[f"lo_{sc}"].to_numpy(), C[f"hi_{sc}"].to_numpy()
            cls = np.where(~np.isfinite(lo) | ~np.isfinite(t), "no_data",
                           np.where(lo > t, "good", np.where(hi < t, "poor", "indistinguishable")))
            C[f"cls_{sc}_{y}"] = cls
        nat[y] = C[["pid", "role", "stable", "cultivated_test"] + [f"cls_{s}_{y}" for s in ("loc", "bio")]]
    N = nat[2022].merge(nat[2025][["pid", "cls_loc_2025", "cls_bio_2025"]], on="pid")
    sanity, null = {}, {}
    for sc in ("loc", "bio"):
        for lab, m in {"stable naturals": N.stable, "all naturals": N.role == "good",
                       "cropland": (N.role == "bad") & N.cultivated_test.astype(bool)}.items():
            v = N.loc[m, f"cls_{sc}_2022"]
            sanity[f"{sc} {lab}"] = v[v != "no_data"].value_counts(normalize=True).round(4).to_dict()
        a, b = N[f"cls_{sc}_2022"], N[f"cls_{sc}_2025"]
        # null = untransformed points that are NOT in the stable good pool (the pool is good by construction)
        k = (a != "no_data") & (b != "no_data") & (N.role == "good") & ~N.stable
        null[sc] = {"naturals_same_class": float((a[k] == b[k]).mean()), "population": "non-stable naturals",
                    "crosstab": pd.crosstab(a[k], b[k], normalize="index").round(4).to_dict(orient="index")}
    (paths.RESULTS / "trend_condition_transitions.json").write_text(json.dumps(
        {"abandoned": tr, "national_naturals_null": null, "national_sample_class_2022": sanity}, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "matrix"}, indent=1, default=str)[:3000])
    for k, v in out["matrix"].items():
        print(k, "scored", v["n_scored"], "overall", v["all_share"])
        print(pd.DataFrame(v["row_share"]).T.to_string())
    print(json.dumps(sanity, indent=1))
    print(json.dumps(null, indent=1)[:1500])


if __name__ == "__main__":
    main()
