#!/usr/bin/env python
"""Analysis 3, follow-up -- reference-anchored trajectory.

The coordinator confirmed (by direct computation, replicated here) that the
positive drift found in 03_trajectory_comparison.py is a genuine common-mode
signal shared by good/bad/unlabelled alike (median raw naturalness-axis
projection, pixel grain, by role, 2017-2025 -- a 2019 trough, 2022 peak,
consistent with Eastern Cape rainfall: the ~2015-2019 drought bottoming out
in 2019 into the 2020-2023 La Nina wet years), not an artefact of any one
class. This script re-runs the SAME Theil-Sen + Mann-Kendall + p-value
classification as 03_trajectory.py, but on each pixel/stand's naturalness-
axis level *relative to a contemporaneous natural-reference level*, so the
shared climate mode is removed before fitting a trend:

    anchored_c[unit, year] = raw_c[unit, year] - reference_c[unit or AOI, year]

Two references, both built from `ref_role == "good"` pixels only:
  * global -- median raw c_year over ALL good pixels, that year (AOI-wide).
  * local  -- median raw c_year, that year, pooled over the good pixels of the
             **32 nearest good stands within 50 km** of the probe's own stand
             (excluding good stands within 3 km of it -- the same
             n_donors/max_km/exclude_km defaults 04_condition.py's `local`
             scope uses, so "local" means the same thing here as everywhere
             else in this codebase). Stand centroids + a single KD-tree
             query, per the coordinator's "keep it simple" instruction --
             this is NOT the full PoolBuilder/donor-survey-year machinery
             04_condition.py uses for DoR (that anchors each donor to its OWN
             survey year, which would give every probe the SAME year-2022
             donor slice regardless of probe year here, since every SA stand's
             survey_year==2022 -- the opposite of what a contemporaneous
             climate reference needs).

Reuses `condition.trend.zscore_by_group` / `theil_sen_mann_kendall` /
`classify_trend` from the pipeline source tree (import only, no edits, via
`common.condition_trend()`/`common.fit_anchored()`) so the anchored
classification is produced by the exact same code as 03_trajectory.py,
gate=None (p-value fallback), same as the SA pilot's own un-calibrated run.
(03c_null_calibrated_gate.py reuses the SAME reference series built here --
see common.py's "reference-anchored trajectory" section -- with a
leave-block-out natural-null gate instead of gate=None.)

GUARDED for nothing -- every input this needs already exists
(trajectory.parquet, trajectory_pixels.parquet, polygons_geo.parquet,
pixel_polygons.parquet, pixel_roles.parquet). Read-only against pipeline/,
data/, outputs/.

Writes compare/figures/03b_*.png and compare/results_03b_anchored.json.

Run:  ~/.pixi/envs/geo/python.exe compare/03b_reference_anchored_trajectory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

YEARS = C.AEF_YEARS
CYR = C.CYR
RESULTS_JSON = C.COMPARE / "results_03b_anchored.json"
RESULTS: dict = {}


def _corr(x, y, label):
    return C.corr_report(x, y, label)


# ---------------------------------------------------------------------------
# 0. verify the coordinator's drift numbers (pixel-grain median by role)
# ---------------------------------------------------------------------------

def verify_and_plot_drift():
    con = duckdb.connect()
    cols = ", ".join(f"median(c_{y}) as c_{y}" for y in YEARS)
    df = con.execute(f"""
        select r.role, {cols}
        from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}') t
        join read_parquet('{C.PIXEL_ROLES.as_posix()}') r using(pixel_id)
        group by r.role order by r.role
    """).fetchdf().set_index("role")
    print("pixel-grain MEDIAN raw naturalness-axis projection by role, by year "
          "(replicates the coordinator's numbers):")
    print(df.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    label = {"good": "good (natural reference)", "bad": "dårlig (cultivated)",
             "unlabelled": "unlabelled (abandoned field)", "conflict": "conflict"}
    for role in ["good", "unlabelled", "bad"]:
        ax.plot(YEARS, df.loc[role, CYR].to_numpy(), marker="o", label=label[role])
    ax.axvline(2019, color="grey", ls="--", lw=1, alpha=0.6)
    ax.axvline(2022, color="grey", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("year"); ax.set_ylabel("median naturalness-axis projection (raw)")
    ax.set_title("Common-mode drift: 2019 trough, 2022 peak, ALL roles alike\n"
                  "(pixel grain, median by role)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03b_pixel_median_axis_by_role.png", dpi=150)
    plt.close(fig)

    gap = float(df.loc["good", "c_2017"] - df.loc["unlabelled", "c_2017"])
    gap_end = float(df.loc["good", "c_2025"] - df.loc["unlabelled", "c_2025"])
    print(f"\ngood-abandoned gap: {gap:.3f} (2017) -> {gap_end:.3f} (2025) "
          f"({'narrows' if gap_end < gap else 'widens'} only slightly)")
    RESULTS["drift_verification"] = {
        "median_c_by_role_by_year": df.reset_index().to_dict(orient="records"),
        "good_unlab_gap_2017": gap, "good_unlab_gap_2025": gap_end,
    }
    return df


def climate_proxy_check():
    """Optional (B): AOI-mean raw GPP_YYYY (2017-2022, national
    abandoned_ag_gpp_2000_2022_SA.parquet, ~33.4M rows keyed by a GeoJSON-like
    `geo` string, no bioregion/pixel_id column) vs the naturalness-axis
    common-mode signal above, same years. Cheap (~20 s duckdb regexp scan)."""
    src = C.ROOT.parent / "data" / "abandoned_ag_gpp_2000_2022_SA.parquet"
    if not src.exists():
        print(f"\n(climate proxy check skipped: {src} not found)")
        return None
    con = duckdb.connect()
    gcols = ", ".join(f"avg(GPP_{y}) as g{y}" for y in range(2017, 2023))
    q = f"""
        with parsed as (
          select
            try_cast(regexp_extract(geo, '\\[(-?[0-9.]+), (-?[0-9.]+)\\]', 1) as double) as lon,
            try_cast(regexp_extract(geo, '\\[(-?[0-9.]+), (-?[0-9.]+)\\]', 2) as double) as lat,
            * exclude (geo)
          from read_parquet('{src.as_posix()}')
        )
        select count(*) as n, {gcols}
        from parsed
        where lon between 28.5 and 29.0 and lat between -32.5 and -32.0
    """
    df = con.execute(q).fetchdf()
    gpp = df.iloc[0][[f"g{y}" for y in range(2017, 2023)]].to_numpy(dtype=float)
    print(f"\nAOI-mean raw GPP (abandoned_ag_gpp_2000_2022_SA.parquet, "
          f"n={int(df['n'].iloc[0]):,} points in the box), 2017-2022:")
    print(dict(zip(range(2017, 2023), gpp.round(1))))
    RESULTS["climate_proxy"] = {"n_points": int(df["n"].iloc[0]),
                                "aoi_mean_gpp_2017_2022": gpp.tolist()}
    return gpp


# ---------------------------------------------------------------------------
# 1. reference levels -- shared with 03c, see common.py
# ---------------------------------------------------------------------------

stand_centroids = C.stand_centroids
global_reference = C.global_reference
local_neighbours = C.local_neighbours
local_reference = C.local_reference


# ---------------------------------------------------------------------------
# 2. anchor + refit, stand and pixel grain
# ---------------------------------------------------------------------------

def _fit(mat: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    feat = C.fit_anchored(mat, groups)
    trend = C.condition_trend()
    feat["trajectory"] = trend.classify_trend(feat, alpha=0.05, sd_stable=0.30,
                                              min_slope=0.0, gate=None)
    return feat


def stand_grain(polygons: pd.DataFrame, global_ref: np.ndarray,
                local_ref: pd.DataFrame) -> pd.DataFrame:
    traj = pd.read_parquet(C.require(C.TRAJECTORY))
    raw = traj[CYR].to_numpy(dtype=np.float64)
    groups = traj["forest_type"].to_numpy()

    anchored_global = raw - global_ref[None, :]
    lr = traj[["poly_id"]].merge(local_ref, on="poly_id", how="left")[CYR].to_numpy(dtype=np.float64)
    anchored_local = raw - lr

    feat_g = _fit(anchored_global, groups)
    feat_l = _fit(anchored_local, groups)
    out = traj[["poly_id", "ref_role", "forest_type"]].copy()
    out["trajectory_raw"] = traj["trajectory"]
    out["sen_slope_raw"] = traj["sen_slope"]
    out["trajectory_global"] = feat_g["trajectory"].to_numpy()
    out["sen_slope_global"] = feat_g["sen_slope"].to_numpy()
    out["trajectory_local"] = feat_l["trajectory"].to_numpy()
    out["sen_slope_local"] = feat_l["sen_slope"].to_numpy()
    return out


def pixel_grain(polygons: pd.DataFrame, global_ref: np.ndarray,
                local_ref: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    cols = ", ".join(["pixel_id", "forest_type"] + CYR)
    px = con.execute(f"select {cols} from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}')").fetchdf()
    raw = px[CYR].to_numpy(dtype=np.float64)
    groups = px["forest_type"].to_numpy()

    owner = px[["pixel_id"]].merge(C.pixel_owner_stand(), on="pixel_id", how="left")

    lr_arr = owner.merge(local_ref, on="poly_id", how="left")[CYR].to_numpy(dtype=np.float64)

    anchored_global = raw - global_ref[None, :]
    anchored_local = raw - lr_arr

    print(f"  fitting {len(px):,} pixel-series x2 (global/local anchored) ...")
    feat_g = _fit(anchored_global, groups)
    feat_l = _fit(anchored_local, groups)

    roles = pd.read_parquet(C.require(C.PIXEL_ROLES))[["pixel_id", "role"]]
    out = px[["pixel_id"]].merge(roles, on="pixel_id", how="left")
    out["trajectory_global"] = feat_g["trajectory"].to_numpy()
    out["sen_slope_global"] = feat_g["sen_slope"].to_numpy()
    out["trajectory_local"] = feat_l["trajectory"].to_numpy()
    out["sen_slope_local"] = feat_l["sen_slope"].to_numpy()
    return out


# ---------------------------------------------------------------------------
# 3. class-count report + redo the cross-method comparison
# ---------------------------------------------------------------------------

def report_class_counts(stand: pd.DataFrame, pixel: pd.DataFrame):
    print("\n" + "=" * 78)
    print("CLASS COUNTS: raw vs reference-anchored (stand grain)")
    print("=" * 78)
    for variant in ["raw", "global", "local"]:
        col = f"trajectory_{variant}"
        print(f"\n--- {variant} ---")
        ct = pd.crosstab(stand["ref_role"], stand[col])
        print(ct.to_string())
    bad = stand[stand["ref_role"] == "bad"]
    for variant in ["raw", "global", "local"]:
        col = f"trajectory_{variant}"
        frac_improving = float((bad[col] == "improving").mean())
        frac_declining = float((bad[col] == "declining").mean())
        print(f"cultivated stands, {variant}: improving={frac_improving:.1%}, "
              f"declining={frac_declining:.1%}")

    print("\n" + "=" * 78)
    print("CLASS COUNTS: raw vs reference-anchored (pixel grain)")
    print("=" * 78)
    raw_px_ct = None
    con = duckdb.connect()
    raw_px = con.execute(f"""
        select r.role, t.trajectory, t.sen_slope
        from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}') t
        join read_parquet('{C.PIXEL_ROLES.as_posix()}') r using(pixel_id)
    """).fetchdf()
    print("\n--- raw ---")
    print(pd.crosstab(raw_px["role"], raw_px["trajectory"]).to_string())
    for variant in ["global", "local"]:
        col = f"trajectory_{variant}"
        print(f"\n--- {variant} ---")
        print(pd.crosstab(pixel["role"], pixel[col]).to_string())
    bad_px = pixel[pixel["role"] == "bad"]
    raw_bad_px = raw_px[raw_px["role"] == "bad"]
    print(f"\ncultivated PIXELS, raw: improving={float((raw_bad_px.trajectory=='improving').mean()):.1%}, "
          f"declining={float((raw_bad_px.trajectory=='declining').mean()):.1%}")
    for variant in ["global", "local"]:
        col = f"trajectory_{variant}"
        print(f"cultivated PIXELS, {variant}: "
              f"improving={float((bad_px[col]=='improving').mean()):.1%}, "
              f"declining={float((bad_px[col]=='declining').mean()):.1%}")

    RESULTS["stand_class_counts"] = {
        v: pd.crosstab(stand["ref_role"], stand[f"trajectory_{v}"]).to_dict()
        for v in ["raw", "global", "local"]
    }
    RESULTS["pixel_class_counts"] = {
        "raw": pd.crosstab(raw_px["role"], raw_px["trajectory"]).to_dict(),
        **{v: pd.crosstab(pixel["role"], pixel[f"trajectory_{v}"]).to_dict()
           for v in ["global", "local"]},
    }
    RESULTS["cultivated_stand_rates"] = {
        v: {"improving": float((bad[f"trajectory_{v}"] == "improving").mean()),
            "declining": float((bad[f"trajectory_{v}"] == "declining").mean())}
        for v in ["raw", "global", "local"]
    }

    fig, ax = plt.subplots(figsize=(7, 4.5))
    variants = ["raw", "global", "local"]
    x = np.arange(len(variants))
    imp = [RESULTS["cultivated_stand_rates"][v]["improving"] for v in variants]
    dec = [RESULTS["cultivated_stand_rates"][v]["declining"] for v in variants]
    w = 0.35
    ax.bar(x - w / 2, imp, w, label="improving")
    ax.bar(x + w / 2, dec, w, label="declining")
    ax.set_xticks(x); ax.set_xticklabels(["raw\n(phase 1)", "global-anchored", "local-anchored"])
    ax.set_ylabel("share of cultivated (dårlig) stands")
    ax.set_title("Reference anchoring collapses the cultivated-'improving' rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03b_cultivated_rates_raw_vs_anchored.png", dpi=150)
    plt.close(fig)


def redo_cross_method(stand: pd.DataFrame, pixel: pd.DataFrame):
    """Same crosstabs/correlations as 03_trajectory_comparison.py's
    stand_level()/pixel_level(), fed the LOCAL-anchored classes/slopes
    (the more defensible of the two anchoring choices -- see COMPARISON.md)."""
    print("\n" + "=" * 78)
    print("CROSS-METHOD COMPARISON, LOCAL-ANCHORED")
    print("=" * 78)
    stand = stand.assign(stand_id=C.strip_layer_prefix(stand["poly_id"]))
    base = C.load_baseline_with_mapping()
    agg = base.groupby("stand_id").agg(
        frac_traj_class_1=("trajectory_class", lambda s: float((s == 1).mean())),
        mean_gpp_slope=("gpp_slope", "mean"), mean_svh_slope=("svh_slope", "mean"),
    ).reset_index()
    m = stand.merge(agg, on="stand_id", how="inner")
    new_improving = (m["trajectory_local"] == "improving")
    old_mostly = (m["frac_traj_class_1"] >= 0.5)
    agree = float((new_improving == old_mostly).mean())
    kappa = float(cohen_kappa_score(new_improving, old_mostly))
    print(f"stand grain (n={len(m)}): new-'improving'(local-anchored) vs "
          f"old-'mostly recovering': agreement={agree:.3f}, kappa={kappa:.3f} "
          f"(raw/phase-1 was agreement=0.208, kappa=-0.021)")
    r_gpp = _corr(m["sen_slope_local"], m["mean_gpp_slope"],
                 "anchored sen_slope (local) vs existing mean gpp_slope")
    r_svh = _corr(m["sen_slope_local"], m["mean_svh_slope"],
                 "anchored sen_slope (local) vs existing mean svh_slope")

    match = C.build_pixel_match()
    base_r = base.rename(columns={"sen_slope": "existing_sen_slope"})
    bm = match.merge(base_r, on=["pixel_id_existing", "stand_id"], how="left")
    px_anchored = pixel.rename(columns={"pixel_id": "nearest_pixel_id"})
    mm = bm.merge(px_anchored[["nearest_pixel_id", "trajectory_local", "sen_slope_local"]],
                 on="nearest_pixel_id", how="left")
    ct = pd.crosstab(mm["trajectory_local"], mm["trajectory_class_label"])
    print(f"\npixel grain (n={len(mm):,}) new (local-anchored) trajectory x "
          "existing raster class:")
    print(ct.to_string())
    r_gpp_px = _corr(mm["sen_slope_local"], mm["gpp_slope"],
                     "pixel: anchored sen_slope (local) vs existing gpp_slope")
    r_svh_px = _corr(mm["sen_slope_local"], mm["svh_slope"],
                     "pixel: anchored sen_slope (local) vs existing svh_slope")

    RESULTS["cross_method_local_anchored"] = {
        "stand": {"n": int(len(m)), "agreement": agree, "kappa": kappa,
                  "corr_vs_gpp_slope": r_gpp, "corr_vs_svh_slope": r_svh},
        "pixel": {"n": int(len(mm)), "crosstab": ct.to_dict(),
                  "corr_vs_gpp_slope": r_gpp_px, "corr_vs_svh_slope": r_svh_px},
    }


def main():
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    verify_and_plot_drift()
    climate_proxy_check()

    print("\nbuilding stand centroids + local (32-nearest-good-stand, 3-50km) "
          "reference series ...")
    polygons = stand_centroids()
    g_ref = global_reference()
    neigh = local_neighbours(polygons)
    l_ref = local_reference(polygons, neigh)

    print("\nrefitting Theil-Sen/Mann-Kendall on the anchored series "
          "(stand grain) ...")
    stand = stand_grain(polygons, g_ref, l_ref)
    print("\nrefitting Theil-Sen/Mann-Kendall on the anchored series "
          "(pixel grain -- this is the slow part) ...")
    pixel = pixel_grain(polygons, g_ref, l_ref)

    report_class_counts(stand, pixel)
    redo_cross_method(stand, pixel)

    RESULTS_JSON.write_text(json.dumps(RESULTS, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
