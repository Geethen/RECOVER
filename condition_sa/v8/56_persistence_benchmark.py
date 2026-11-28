"""Is the persistence benchmark circular? (user, 2026-10-20)

The deployed benchmark (49_ section C) compares old-field persistence 2022 -> 2025 with untransformed national points
OUTSIDE the stable reference pool. The stability rule uses 2017-2025 embeddings, i.e. the two scoring years, and
removes the least variable points, so it can push the benchmark's persistence down. Here the same matched comparison
(bioregion x decile of the 2022 distance from the threshold) is repeated with benchmarks that do not use 2022/2025:

  nonstable_1725   deployed benchmark (reproduces 49_)
  all              every untransformed point, no stability selection
  nonstable_1721   not stable by a 2017-2021 rule (iav_1721 <= 2nd pct of cropland iav_1721 in the bioregion)
  stable_1721      stable by the 2017-2021 rule

Old fields: positive-trend land (traj 1-3, not NIAPS), reported bioregions, bioregion score.
Output: results/persistence_benchmark.json. Run: pixi run python v8/56_persistence_benchmark.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import deploy
import lib

_s = importlib.util.spec_from_file_location("rb", lib.HERE / "49_paper_robustness.py")
rb = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rb)
R = lib.HERE / "results"


def main():
    pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    tr = pd.read_parquet(R / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class"])
    px = rb.load_pixels()
    d = pts.drop(columns=["lon", "lat"]).merge(tr, on=["lon5", "lat5"], how="inner").set_index("pid")
    d = d.join(px[2022], how="inner").join(px[2025][["dor_bio", "lo_bio", "hi_bio", "cls_bio"]], rsuffix="_25")
    d = d[~d.bioregion_id.isin(list(deploy.SKIP)) & d.sanlc_2022.isin([1, 2])]
    d = d[d.traj_class.isin([1, 2, 3]) & (d.niaps == 0) & d.dor_bio.notna()].copy()
    d["c22"], d["c25"] = d.cls_bio.astype(str), d.cls_bio_25.astype(str)

    thr22 = json.loads((R / "v8_local_thresholds_2022.json").read_text())
    thr25 = json.loads((R / "v8_local_thresholds_2025.json").read_text())
    t = lambda s, th: s.bioregion_id.map(lambda b: th.get(str(int(b)), {}).get("bio", np.nan)).to_numpy(float)

    C = pd.read_parquet(R / "v8_local_national_2022.parquet")
    C = C[C.reported]
    P = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "iav_1721"])
    C = C.merge(P, on="pid", how="left")
    crop = C[(C.role == "bad") & C.cultivated_test.astype(bool)]
    cut = crop.groupby("bioregion_id").iav_1721.quantile(deploy.CUT)
    nat = C[C.role == "good"].copy()
    nat["stable_1721"] = nat.iav_1721 <= nat.bioregion_id.map(cut)
    n25 = pd.read_parquet(R / "v8_local_national_2025.parquet", columns=["pid", "dor_bio", "lo_bio", "hi_bio"])
    nat = nat.merge(n25, on="pid", suffixes=("", "_25"))
    nat["c22"] = rb.classify(nat.lo_bio.to_numpy(), nat.hi_bio.to_numpy(), t(nat, thr22))
    nat["c25"] = rb.classify(nat.lo_bio_25.to_numpy(), nat.hi_bio_25.to_numpy(), t(nat, thr25))
    for df in (nat, d):
        th = t(df, thr22)
        df["margin"] = np.where(df.c22 == "good", df.lo_bio - th, np.where(df.c22 == "poor", th - df.hi_bio, np.nan))

    bench = {"nonstable_1725": ~nat.stable, "all": nat.stable | ~nat.stable,
             "nonstable_1721": ~nat.stable_1721, "stable_1721": nat.stable_1721}
    res = {"n_untransformed": int(len(nat)), "share_stable_1725": round(float(nat.stable.mean()), 4),
           "share_stable_1721": round(float(nat.stable_1721.mean()), 4),
           "overlap_stable_1721_in_1725": round(float(nat.loc[nat.stable_1721, "stable"].mean()), 4)}
    for cls in ("good", "poor"):
        a = d[d.c22 == cls]
        edges = np.unique(np.nanquantile(a.margin, np.linspace(0, 1, 11)))
        binf = lambda m: np.clip(np.searchsorted(edges, m) - 1, 0, len(edges) - 2)
        a = a.assign(bin=binf(a.margin))
        out = {"old_fields_observed": round(float((a.c25 == cls).mean()), 4), "n_old_field_pixels": int(len(a))}
        for name, sel in bench.items():
            n = nat[sel & (nat.c22 == cls)]
            n = n.assign(bin=binf(n.margin))
            rate = n.assign(keep=n.c25 == cls).groupby(["bioregion_id", "bin"]).keep.agg(["mean", "size"])
            rate = rate[rate["size"] >= 10]["mean"]
            exp = rate.reindex(pd.MultiIndex.from_arrays([a.bioregion_id, a.bin])).to_numpy()
            ok = np.isfinite(exp)
            out[name] = {"unmatched": round(float((n.c25 == cls).mean()), 4), "n_points": int(len(n)),
                         "matched_expected": round(float(np.nanmean(exp)), 4),
                         "old_fields_on_matched": round(float((a.c25[ok] == cls).mean()), 4),
                         "matched_share": round(float(ok.mean()), 4)}
        res[f"{cls} in 2022"] = out
    (R / "persistence_benchmark.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
