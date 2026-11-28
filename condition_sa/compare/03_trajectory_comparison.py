#!/usr/bin/env python
"""Analysis 3 -- trajectory: new (AlphaEarth naturalness-axis) vs existing
(GPP+SVH Theil-Sen/Mann-Kendall) trend classes, pixel and stand grain.

Runs NOW: only needs outputs/data/trajectory.parquet, trajectory_pixels.parquet
(both already produced by 03_trajectory.py) and compare/baseline_existing.parquet
+ data/stand_pixelid_mapping.parquet (both already produced by the parallel
baseline agent). Does not touch condition.parquet / pixel_condition.parquet.

Restricted to the 375 unlabelled (abandoned-field) stands, of which 327 have
>=1 existing point mapped inside them (55,551 points total) -- the baseline
agent's stand_pixelid_mapping.parquet only covers this layer (CHANGES_SA.md
§1). "good"/"bad" reference stands have no existing-method comparison point.

Writes:
  compare/figures/03_*.png
  compare/results_03_trajectory.json  -- every number this script prints, for
                                         COMPARISON.md to quote verbatim.

Run:  ~/.pixi/envs/geo/python.exe compare/03_trajectory_comparison.py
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
from scipy import stats
from sklearn.metrics import cohen_kappa_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_JSON = C.COMPARE / "results_03_trajectory.json"
RESULTS: dict = {}


def _corr(x, y, label):
    """Spearman + Pearson on the finite pairs of (x, y); records n, both r's, p's."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3:
        print(f"  {label}: n={n}, too few to correlate")
        return {"n": n}
    sr, sp = stats.spearmanr(x[ok], y[ok])
    pr, pp = stats.pearsonr(x[ok], y[ok])
    print(f"  {label}: n={n}  spearman r={sr:.3f} (p={sp:.2g})  "
          f"pearson r={pr:.3f} (p={pp:.2g})")
    return {"n": n, "spearman_r": float(sr), "spearman_p": float(sp),
            "pearson_r": float(pr), "pearson_p": float(pp)}


# ---------------------------------------------------------------------------
# A. stand grain
# ---------------------------------------------------------------------------

def stand_level():
    print("\n" + "=" * 78)
    print("A. STAND GRAIN")
    print("=" * 78)
    traj = pd.read_parquet(C.require(C.TRAJECTORY))
    traj = traj.assign(stand_id=C.strip_layer_prefix(traj["poly_id"]))

    base = C.load_baseline_with_mapping()
    # per-stand aggregate of the existing method's per-point columns
    agg = base.groupby("stand_id").agg(
        n_existing_points=("pixel_id_existing", "size"),
        frac_traj_class_1=("trajectory_class", lambda s: float((s == 1).mean())),
        mean_gpp_slope=("gpp_slope", "mean"),
        mean_svh_slope=("svh_slope", "mean"),
        mean_recovery_score=("recovery_score", "mean"),
        n_sen_slope=("sen_slope", lambda s: int(s.notna().sum())),
        mean_sen_slope=("sen_slope", "mean"),
    ).reset_index()

    m = traj.merge(agg, on="stand_id", how="inner")
    print(f"{len(m)} unlabelled stands have >=1 mapped existing point "
          f"(of {len(traj[traj.ref_role == 'unlabelled'])} unlabelled stands total, "
          f"{agg['n_existing_points'].sum():,} existing points)")

    # ---- cross-tab: new stand trajectory x existing per-stand recovering-fraction bucket
    m["existing_bucket"] = pd.cut(
        m["frac_traj_class_1"], bins=[-0.01, 0.0, 0.5, 0.99, 1.0],
        labels=["0% recovering (class 0 only)", "<50% recovering",
                "50-99% recovering", "100% recovering (class 1 only)"])
    ct = pd.crosstab(m["trajectory"], m["existing_bucket"])
    print("\nnew stand trajectory x share of the stand's existing points the "
          "OLD method's raster called 'both recovering' (class 1):")
    print(ct.to_string())

    # ---- agreement: new 'improving' as a stand-in for old 'recovering'
    new_improving = (m["trajectory"] == "improving")
    old_mostly_recovering = (m["frac_traj_class_1"] >= 0.5)
    agree = float((new_improving == old_mostly_recovering).mean())
    kappa = float(cohen_kappa_score(new_improving, old_mostly_recovering))
    print(f"\nnew-'improving' vs old-'mostly recovering' (>=50% of the stand's "
          f"points at raster class 1): agreement={agree:.3f}, kappa={kappa:.3f}")
    print("  NOTE: baseline_existing.parquet is a census of the OLD method's "
          "*recovering-only* filter output (its own README) -- it structurally "
          "cannot contain a 'declining'/'stable' *class* the way the raster "
          "would for a random pixel, only 'recovering' (1) or "
          "'niaps/lc-excluded' (0). This crosstab is therefore an agreement "
          "check on ONE class (recovering/improving), not a full confusion "
          "matrix -- see caveats in COMPARISON.md.")

    # ---- slope correlations
    print("\nslope correlations (stand grain):")
    r_gpp = _corr(m["sen_slope"], m["mean_gpp_slope"], "new sen_slope (axis, z/yr) vs existing mean gpp_slope")
    r_svh = _corr(m["sen_slope"], m["mean_svh_slope"], "new sen_slope (axis, z/yr) vs existing mean svh_slope")
    sub = m[m["n_sen_slope"] > 0]
    print(f"  {len(sub)}/{len(m)} stands have >=1 existing point with a sparse "
          f"trajectory_analysis_results.parquet sen_slope match "
          f"({agg['n_sen_slope'].sum()} existing points total, "
          f"{agg['n_sen_slope'].sum() / agg['n_existing_points'].sum():.2%} "
          "of mapped points -- expected, it's a national 500k-pt sample, see "
          "baseline_existing_README.md)")
    r_sen = _corr(sub["sen_slope"], sub["mean_sen_slope"],
                  "new sen_slope (axis, z/yr) vs existing sen_slope (GPP TS, sparse)")

    # ---- figure: new stand trajectory class vs mean recovery_score
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    order = ["declining", "stable", "fluctuating", "improving"]
    data = [m.loc[m["trajectory"] == t, "mean_recovery_score"].dropna() for t in order]
    ax.boxplot(data, tick_labels=order, showmeans=True)
    ax.set_ylabel("existing recovery_score (mean of the stand's existing points)")
    ax.set_xlabel("new stand trajectory class")
    ax.set_title("Stand grain: new trajectory class vs existing recovery_score\n"
                  f"(n={len(m)} unlabelled stands with a baseline match)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_stand_trajectory_vs_recovery_score.png", dpi=150)
    plt.close(fig)

    RESULTS["stand_level"] = {
        "n_stands_matched": int(len(m)),
        "n_unlabelled_stands_total": int(len(traj[traj.ref_role == "unlabelled"])),
        "n_existing_points_total": int(agg["n_existing_points"].sum()),
        "crosstab_trajectory_x_existing_bucket": ct.to_dict(),
        "new_improving_vs_old_recovering_agreement": agree,
        "new_improving_vs_old_recovering_kappa": kappa,
        "corr_sen_slope_vs_gpp_slope": r_gpp,
        "corr_sen_slope_vs_svh_slope": r_svh,
        "corr_sen_slope_vs_existing_sen_slope_sparse": r_sen,
        "n_stands_with_sparse_sen_slope": int(len(sub)),
    }
    return traj, m


# ---------------------------------------------------------------------------
# B. pixel grain
# ---------------------------------------------------------------------------

def pixel_level():
    print("\n" + "=" * 78)
    print("B. PIXEL GRAIN")
    print("=" * 78)
    match = C.build_pixel_match()
    base = C.load_baseline_with_mapping().rename(columns={
        "sen_slope": "existing_sen_slope", "mk_z": "existing_mk_z",
        "mk_p_value": "existing_mk_p_value"})
    bm = match.merge(base, on=["pixel_id_existing", "stand_id"], how="left")

    con = duckdb.connect()
    # pull the new pixel-grain trajectory row for exactly the matched pixel ids
    ids = ",".join(str(int(i)) for i in bm["nearest_pixel_id"].unique())
    tp = con.execute(f"""
        select pixel_id as nearest_pixel_id, trajectory, sen_slope as new_sen_slope,
               mk_p as new_mk_p, sd as new_sd
        from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}')
        where pixel_id in ({ids})
    """).fetchdf()
    m = bm.merge(tp, on="nearest_pixel_id", how="left")
    print(f"{len(m):,} existing points matched to a new 10 m pixel "
          f"(median distance {m['nearest_dist_m'].median():.2f} m, "
          f"p90 {m['nearest_dist_m'].quantile(0.9):.2f} m, "
          f"max {m['nearest_dist_m'].max():.2f} m -- method: nearest new pixel "
          "belonging to the same stand; see common.build_pixel_match)")

    ct = pd.crosstab(m["trajectory"], m["trajectory_class_label"])
    print("\nnew pixel trajectory class x existing raster trajectory_class_label "
          "(sampled at the nearest new pixel):")
    print(ct.to_string())
    print("  (again: baseline_existing rows are ALL pre-filtered 'recovering' "
          "candidates by the old method's own construction, so only classes "
          "'Both recovering' and 'No data/NIAPS excluded' can appear here)")

    print("\nslope correlations (pixel grain, n = existing points with a match):")
    r_gpp = _corr(m["new_sen_slope"], m["gpp_slope"], "new pixel sen_slope vs existing gpp_slope")
    r_svh = _corr(m["new_sen_slope"], m["svh_slope"], "new pixel sen_slope vs existing svh_slope")
    sub = m[m["existing_sen_slope"].notna()]
    print(f"  {len(sub)}/{len(m)} pixels have the sparse existing sen_slope "
          f"({len(sub) / len(m):.2%})")
    r_sen = _corr(sub["new_sen_slope"], sub["existing_sen_slope"],
                  "new pixel sen_slope vs existing sen_slope (GPP TS, sparse)")

    RESULTS["pixel_level"] = {
        "n_matched": int(len(m)),
        "median_match_dist_m": float(m["nearest_dist_m"].median()),
        "p90_match_dist_m": float(m["nearest_dist_m"].quantile(0.9)),
        "crosstab_new_traj_x_existing_class_label": ct.to_dict(),
        "corr_sen_slope_vs_gpp_slope": r_gpp,
        "corr_sen_slope_vs_svh_slope": r_svh,
        "corr_sen_slope_vs_existing_sen_slope_sparse": r_sen,
        "n_pixels_with_sparse_sen_slope": int(len(sub)),
    }
    return m


# ---------------------------------------------------------------------------
# C. investigation -- 26% of cultivated (dårlig) stands classed "improving"
# ---------------------------------------------------------------------------

def investigate_cultivated_improving(traj: pd.DataFrame):
    print("\n" + "=" * 78)
    print("C. WHY ARE 104/400 (26%) CULTIVATED STANDS 'IMPROVING'?")
    print("=" * 78)
    cyrs = [c for c in traj.columns if c.startswith("c_20")]

    by_role = traj.groupby("ref_role").agg(
        n=("poly_id", "size"),
        frac_slope_pos=("sen_slope", lambda s: float((s > 0).mean())),
        mean_slope=("sen_slope", "mean"),
        median_slope=("sen_slope", "median"),
    ).round(4)
    print("\nsen_slope is POSITIVE for almost every stand, in EVERY role "
          "(good/natural, bad/cultivated, unlabelled/abandoned alike) -- this "
          "is the key fact:")
    print(by_role.to_string())

    bad = traj[traj["ref_role"] == "bad"]
    bad_ct = bad["trajectory"].value_counts()
    bad_pct = bad["trajectory"].value_counts(normalize=True).round(4)
    print(f"\ncultivated (dårlig) stands, n={len(bad)}:")
    print(pd.concat([bad_ct, bad_pct], axis=1, keys=["n", "frac"]).to_string())

    by_traj = bad.groupby("trajectory")[["sen_slope", "mk_p", "sd"]].mean().round(4)
    print("\ncultivated stands: mean sen_slope / mk_p / sd BY assigned "
          "trajectory class (all classes trend positive; 'improving' has "
          "similar slope magnitude to 'fluctuating' but lower mk_p / narrower "
          "sd, i.e. a steadier climb clears the p<0.05 significance gate "
          "more often -- this is a noise/power split within one shared "
          "upward drift, not evidence of a distinct recovery process):")
    print(by_traj.to_string())

    # naturalness-axis level, by role, by year -- is the "improving" signal
    # specific to cultivated land or shared by the natural reference too?
    level_by_role = traj.groupby("ref_role")[cyrs].mean().round(4)
    print("\nmean raw naturalness-axis projection by role, by year (rising for "
          "ALL THREE roles, including 'good' natural-reference stands that "
          "should already sit at the ceiling -- if cultivated fields alone "
          "were recovering, 'good' stands should be flat, not climbing at a "
          "similar rate):")
    print(level_by_role.to_string())

    # pixel-grain corroboration
    con = duckdb.connect()
    px_by_role = con.execute(f"""
        select r.role,
          count(*) n,
          avg(case when t.sen_slope > 0 then 1.0 else 0.0 end) frac_pos,
          avg(t.sen_slope) mean_slope,
          sum(case when t.trajectory='improving' then 1 else 0 end) n_improving,
          sum(case when t.trajectory='declining' then 1 else 0 end) n_declining
        from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}') t
        join read_parquet('{C.PIXEL_ROLES.as_posix()}') r using(pixel_id)
        group by 1
    """).fetchdf()
    px_by_role["frac_improving"] = px_by_role["n_improving"] / px_by_role["n"]
    print("\npixel-grain corroboration (2,016,820 pixel-series, independent of "
          "the stand-mean smoothing above):")
    print(px_by_role.to_string(index=False))

    # figure: mean axis trajectory by role, 2017-2025
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    years = [int(c.split("_")[1]) for c in cyrs]
    for role in ["good", "bad", "unlabelled"]:
        ax.plot(years, level_by_role.loc[role, cyrs].to_numpy(), marker="o",
                label={"good": "good (natural reference)",
                       "bad": "dårlig (cultivated)",
                       "unlabelled": "unlabelled (abandoned field)"}[role])
    ax.set_xlabel("year")
    ax.set_ylabel("mean naturalness-axis projection (raw, not z-scored)")
    ax.set_title("All three roles drift upward together, 2017-2025\n"
                  "(evidence the 'improving' signal is AOI-wide, not "
                  "cultivated-specific)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_axis_drift_by_role.png", dpi=150)
    plt.close(fig)

    RESULTS["cultivated_improving_investigation"] = {
        "by_role_slope_summary": by_role.reset_index().to_dict(orient="records"),
        "bad_trajectory_counts": bad_ct.to_dict(),
        "bad_trajectory_frac": bad_pct.to_dict(),
        "bad_by_trajectory_slope_mkp_sd": by_traj.reset_index().to_dict(orient="records"),
        "axis_level_by_role_by_year": level_by_role.reset_index().to_dict(orient="records"),
        "pixel_grain_by_role": px_by_role.to_dict(orient="records"),
        "conclusion": (
            "The 26% 'improving' cultivated-stand rate is NOT a cultivated-"
            "specific recovery signal. sen_slope is positive for 98.75% of "
            "cultivated stands, 97.9% of NATURAL REFERENCE stands and 100% of "
            "abandoned stands alike (near-identical mean magnitude, "
            "0.055-0.067 z/yr) -- a shared, AOI-wide upward drift on the "
            "naturalness axis that predates any land-use interpretation. "
            "Candidate drivers (not adjudicated here, no independent data "
            "checked): (a) genuine widespread greening from Eastern Cape "
            "rainfall recovery after the ~2015-2019 multi-year drought into "
            "wetter 2020-2023 La Nina years, which would lift crop vigour "
            "and natural vegetation alike, not just abandoned land; (b) a "
            "systematic AlphaEarth annual-embedding artefact (processing-"
            "baseline or compositing changes across 2017-2025 pushing the "
            "same ground toward the 'natural' pole every year, independent "
            "of true land cover). Within that shared drift, 'improving' vs "
            "'stable' cultivated stands differ mainly in how little year-to-"
            "year noise (sd) surrounds the same-sized slope, not in the "
            "slope itself -- i.e. the classifier is partly just picking out "
            "the least-noisy series to call significant, which is exactly "
            "the underpowered-p-value failure mode CHANGES_SA.md already "
            "flags for the missing-Hansen fallback."
        ),
    }


# ---------------------------------------------------------------------------
# D. the near-absent 'declining' class
# ---------------------------------------------------------------------------

def investigate_declining_absence(traj: pd.DataFrame):
    print("\n" + "=" * 78)
    print("D. WHY IS 'DECLINING' NEAR-ABSENT? (1/2,821 stands, 1,135/2,016,820 pixels)")
    print("=" * 78)
    neg = traj[traj["sen_slope"] < 0]
    neg_sig = neg[neg["mk_p"] < 0.05]
    print(f"stands with ANY negative sen_slope: {len(neg)}/{len(traj)} "
          f"({len(neg) / len(traj):.2%})")
    print(f"of those, significant at p<0.05 (-> classified 'declining'): "
          f"{len(neg_sig)}/{len(neg)}")
    print(neg[["poly_id", "ref_role", "sen_slope", "mk_p", "sd"]]
          .sort_values("sen_slope").head(10).to_string(index=False))

    con = duckdb.connect()
    px = con.execute(f"""
        select count(*) n_total,
          sum(case when sen_slope<0 then 1 else 0 end) n_neg,
          sum(case when sen_slope<0 and mk_p<0.05 then 1 else 0 end) n_neg_sig
        from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}')
    """).fetchdf().iloc[0]
    print(f"\npixel grain: {int(px.n_neg)}/{int(px.n_total)} pixels "
          f"({px.n_neg / px.n_total:.3%}) have ANY negative slope; "
          f"{int(px.n_neg_sig)} of those clear p<0.05 and are classed "
          "'declining'.")

    RESULTS["declining_absence"] = {
        "n_stands_negative_slope": int(len(neg)),
        "n_stands_total": int(len(traj)),
        "n_stands_negative_and_significant": int(len(neg_sig)),
        "n_pixels_negative_slope": int(px.n_neg),
        "n_pixels_total": int(px.n_total),
        "n_pixels_negative_and_significant": int(px.n_neg_sig),
        "conclusion": (
            "'declining' is not merely rare because the fallback p-value "
            "rule is underpowered on 9 points (it is, see docs/METHODS.md "
            "point 7 and CHANGES_SA.md §3) -- it is rare because almost "
            "nothing in this AOI has a negative slope to begin with. Only "
            f"{len(neg)}/{len(traj)} stands ({len(neg)/len(traj):.1%}) and "
            f"{int(px.n_neg):,}/{int(px.n_total):,} pixels "
            f"({px.n_neg/px.n_total:.2%}) show ANY sign of decline on the "
            "naturalness axis in 2017-2025, before even applying "
            "significance. This is the same AOI-wide upward drift documented "
            "in section C: with virtually the whole population moving one "
            "direction, there is very little raw material for 'declining' "
            "to be built from, gate or no gate, Hansen or no Hansen. "
            "Genuine local degradation (if present) would need to be a "
            "steeper-than-average negative deviation FROM that shared trend "
            "to register at all under either rule -- something this pilot's "
            "un-calibrated (no Hansen) trajectory step cannot currently "
            "separate from the background drift."
        ),
    }


def main():
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    traj, _ = stand_level()
    pixel_level()
    investigate_cultivated_improving(traj)
    investigate_declining_absence(traj)
    RESULTS_JSON.write_text(json.dumps(RESULTS, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
