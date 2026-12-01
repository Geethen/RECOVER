"""Checks on the trajectory x condition matrix (numbers/trend_condition_matrix.py).

  1. scope vs population: is the local score kinder because of the scope, or because the pixels that get a
     local score (near sampled blocks) are different? Compare BIOREGION classes of local-covered and
     uncovered pixels, pooled and within bioregion.
  2. biome breakdown: groups x classes per biome (VegMap bioregion -> biome, Mucina & Rutherford 2006).
  3. NIAPS circularity: the same matrix with the two-term score (converted + adjacent; old-field scoring run with
     DOR_NO_NIAPS=1), and the invaded-vs-not contrast under both scores. Skipped if that run is missing.

Inputs: the inputs of numbers/trend_condition_matrix.py, results/oldfield_scores_noniaps/
Outputs: results/matrix_checks.json
Run: pixi run python workflow/numbers/matrix_checks.py
"""
import glob
import json

import numpy as np
import pandas as pd

import paths
import shared

pm = paths.load_script("numbers/trend_condition_matrix.py", "pm")

BIOME = {**{b: "Fynbos" for b in (68, 69, 70, 71, 72, 73, 74, 76, 77, 80, 81, 82)},
         **{b: "Succulent Karoo" for b in (1, 31, 39, 40, 67)},
         **{b: "Nama-Karoo" for b in (63, 64, 65)},
         **{b: "Savanna" for b in (6, 7, 8, 30, 87, 88)},
         **{b: "Grassland" for b in (10, 11, 29, 86)},
         20: "Albany Thicket", 15: "Indian Ocean Coastal Belt", 18: "Desert", 13: "Forest", 17: "Forest",
         23: "Azonal", 28: "Azonal"}


def shares(s):
    s = s.astype(str)
    s = s[s != "no_data"]
    return {k: round(float((s == k).mean()), 4) for k in ("good", "indistinguishable", "poor")} | {"n": int(len(s))}


def main():
    d = pm.load()
    d = d[~d.bioregion_id.isin(list(pm.scorer.SKIP)) & d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()].copy()
    g = d.traj_class.astype(int).map(pm.GROUPS)
    g[d.traj_class.isin([1, 2, 3]) & (d.niaps == 1)] = "invaded candidate"
    d["group"] = g
    d["biome"] = d.bioregion_id.astype(int).map(BIOME).fillna("other")
    d["covered"] = d.r_km.notna()
    out = {}

    # 1. scope vs population
    c1 = {}
    for y in (2022, 2025):
        c1[y] = {"bio class, local-covered": shares(d.loc[d.covered, f"cls_bio_{y}"]),
                 "bio class, not covered": shares(d.loc[~d.covered, f"cls_bio_{y}"]),
                 "loc class, covered": shares(d.loc[d.covered, f"cls_loc_{y}"])}
        rows = []
        for b, x in d.groupby("bioregion_id"):
            cv, nc = x[x.covered], x[~x.covered]
            if len(cv) < 1000 or len(nc) < 1000:
                continue
            gb = lambda s: float((s.astype(str) == "good").mean())
            rows.append({"bioregion_id": int(b), "good_bio_covered": gb(cv[f"cls_bio_{y}"]),
                         "good_bio_uncovered": gb(nc[f"cls_bio_{y}"]), "good_loc_covered": gb(cv[f"cls_loc_{y}"])})
        r = pd.DataFrame(rows)
        c1[y]["within_bioregion"] = {
            "n_bioregions": int(len(r)),
            "median_good_bio_covered_minus_uncovered": float((r.good_bio_covered - r.good_bio_uncovered).median()),
            "median_good_loc_minus_bio_on_covered": float((r.good_loc_covered - r.good_bio_covered).median()),
            "rows": r.round(4).to_dict(orient="records")}
    out["scope_vs_population"] = c1

    # 2. biome breakdown, 2022 and 2025, both scopes
    c2 = {}
    for bm, x in d.groupby("biome"):
        e = {"n_pixels": int(len(x)), "area_kha": round(len(x) * pm.HA / 1e3, 1),
             "local_coverage": round(float(x.covered.mean()), 4),
             "group_share": x.group.value_counts(normalize=True).round(4).to_dict()}
        cand = x.traj_class.isin([1, 2, 3])
        e["invaded_share_of_candidates"] = round(float((cand & (x.niaps == 1)).sum() / max(cand.sum(), 1)), 4)
        for y in (2022, 2025):
            for sc in ("bio", "loc"):
                e[f"{sc}_{y}_all"] = shares(x[f"cls_{sc}_{y}"])
                e[f"{sc}_{y}_by_group"] = {grp: shares(z[f"cls_{sc}_{y}"]) for grp, z in x.groupby("group")}
        c2[bm] = e
    out["biome"] = c2

    # 3. NIAPS circularity
    files = [f for f in glob.glob(str(paths.RESULTS / "oldfield_scores_noniaps" / "*2022_*.parquet")) if "tmp" not in f]
    if files:
        n = pd.concat([pd.read_parquet(f, columns=["pid", "cls_loc", "cls_bio", "dor_loc", "dor_bio"]) for f in files])
        n = n.rename(columns=lambda c: c if c == "pid" else f"{c}_2022_non")
        x = d.merge(n, on="pid", how="inner")
        c3 = {"n": int(len(x))}
        for sc in ("bio", "loc"):
            a, b = x[f"cls_{sc}_2022"].astype(str), x[f"cls_{sc}_2022_non"].astype(str)
            k = (a != "no_data") & (b != "no_data")
            c3[f"{sc}_same_class"] = round(float((a[k] == b[k]).mean()), 4)
            c3[f"{sc}_by_group_3term"] = {grp: shares(z[f"cls_{sc}_2022"]) for grp, z in x.groupby("group")}
            c3[f"{sc}_by_group_2term"] = {grp: shares(z[f"cls_{sc}_2022_non"]) for grp, z in x.groupby("group")}
            # invaded minus not, within bioregion, raw DoR, all still-natural pixels
            rows = []
            for bb, z in x.groupby("bioregion_id"):
                inv, no = z[z.niaps == 1], z[z.niaps == 0]
                if len(inv) < 30 or len(no) < 30:
                    continue
                rows.append({"three": float(inv[f"dor_{sc}_2022"].median() - no[f"dor_{sc}_2022"].median())
                             if f"dor_{sc}_2022" in z else np.nan,
                             "two": float(inv[f"dor_{sc}_2022_non"].median() - no[f"dor_{sc}_2022_non"].median())})
            r = pd.DataFrame(rows)
            for t in ("three", "two"):
                c3[f"{sc}_invaded_minus_not_{t}"] = {"n_bioregions": int(len(r)), "median": float(r[t].median()),
                                                     "n_negative": int((r[t] < 0).sum())}
        out["no_niaps"] = c3
    (paths.RESULTS / "matrix_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: (v if k != "biome" else {b: {kk: e[kk] for kk in ("area_kha", "local_coverage",
          "invaded_share_of_candidates", "bio_2022_all", "loc_2022_all")} for b, e in v.items()})
          for k, v in out.items()}, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
