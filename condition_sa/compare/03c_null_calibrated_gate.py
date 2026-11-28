#!/usr/bin/env python
"""Analysis 3, second follow-up -- natural-null, leave-block-out calibrated
slope gate.

03_trajectory.py's own gate (`calibrate_slope_gate`) needs an independent
"known undisturbed" reference to fix the declining/improving classes' false-
positive rate -- in Norway that's Hansen pixels with no recorded forest loss.
This SA pilot has no such product (`CHANGES_SA.md` §3) and falls back to the
raw Mann-Kendall p-value, which 03_trajectory_comparison.py (§3.4) showed
finds almost no `declining` at all, and 03b_reference_anchored_trajectory.py
(§3.5) showed over-triggers `declining` on the reference class itself once
anchored, because the p-value test stays uncalibrated even after anchoring.

The coordinator's insight closing that gap: **after reference-anchoring
(03b), the natural-reference ("good") stands/pixels are BY CONSTRUCTION the
null** -- their anchored sen_slope is "how much a natural-reference unit
drifts relative to its own reference", which should be ~0 plus noise. That is
exactly what `calibrate_slope_gate` needs, in place of Hansen-clean pixels.

Method, reusing 03b's exact reference series (`common.py`, not re-derived):
  1. Anchor every pixel/stand's naturalness-axis series to a contemporaneous
     good-pixel reference (global AOI median, or local = 32 nearest good
     stands within 3-50 km) -- identical to 03b.
  2. Refit Theil-Sen/Mann-Kendall on the anchored series (identical to 03b),
     but do NOT classify with gate=None this time.
  3. **Leave-block-out gate**: for each of the 8 spatial blocks
     (`polygons.parquet`'s `block`, the same 5 km single-linkage clusters
     `04_condition.py` uses for its own leave-block-out threshold), calibrate
     `condition.trend.calibrate_slope_gate` on the anchored `sen_slope` of
     GOOD units OUTSIDE that block only, at `pctl` (2.0 primary, 5.0
     sensitivity) -- so declining/improving are each fixed at `pctl`% FPR on
     natural reference by construction, and no unit's own block informs its
     own gate.
  4. Classify every unit (good/bad/unlabelled) with its own block's gate via
     `condition.trend.classify_trend(gate=(lo, hi))` -- unmodified, so
     `fluctuating`/`stable` still come from its own `sd_stable` branch and
     `no_data` from non-finite `mk_p`, exactly as in 03/03b.

GUARDED for nothing -- same inputs as 03b, all already exist. Read-only
against pipeline/, data/, outputs/ (only imports condition.trend).

Writes compare/figures/03c_*.png and compare/results_03c_null_gate.json.

Run:  ~/.pixi/envs/geo/python.exe compare/03c_null_calibrated_gate.py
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
RESULTS_JSON = C.COMPARE / "results_03c_null_gate.json"
RESULTS: dict = {}
FPR_LEVELS = [2.0, 5.0]  # pctl -- primary, sensitivity


def _corr(x, y, label):
    return C.corr_report(x, y, label)


# ---------------------------------------------------------------------------
# feat tables (anchored, UNCLASSIFIED) + block, for both grains/scopes
# ---------------------------------------------------------------------------

def stand_feat(polygons: pd.DataFrame, g_ref: np.ndarray, l_ref: pd.DataFrame):
    traj = pd.read_parquet(C.require(C.TRAJECTORY))
    raw = traj[CYR].to_numpy(dtype=np.float64)
    groups = traj["forest_type"].to_numpy()
    lr = traj[["poly_id"]].merge(l_ref, on="poly_id", how="left")[CYR].to_numpy(dtype=np.float64)

    meta = traj[["poly_id", "ref_role"]].reset_index(drop=True)
    block_of = polygons.set_index("poly_id")["block"]
    meta["block"] = meta["poly_id"].map(block_of)

    feat_g = pd.concat([meta, C.fit_anchored(raw - g_ref[None, :], groups)], axis=1)
    feat_l = pd.concat([meta, C.fit_anchored(raw - lr, groups)], axis=1)
    return feat_g, feat_l


def pixel_feat(polygons: pd.DataFrame, g_ref: np.ndarray, l_ref: pd.DataFrame):
    con = duckdb.connect()
    cols = ", ".join(["pixel_id", "forest_type"] + CYR)
    px = con.execute(f"select {cols} from read_parquet('{C.TRAJECTORY_PIXELS.as_posix()}')").fetchdf()
    raw = px[CYR].to_numpy(dtype=np.float64)
    groups = px["forest_type"].to_numpy()

    owner = px[["pixel_id"]].merge(C.pixel_owner_stand(), on="pixel_id", how="left")
    lr_arr = owner.merge(l_ref, on="poly_id", how="left")[CYR].to_numpy(dtype=np.float64)

    roles = pd.read_parquet(C.require(C.PIXEL_ROLES))[["pixel_id", "role"]]
    block_of = polygons.set_index("poly_id")["block"]
    meta = px[["pixel_id"]].merge(roles, on="pixel_id", how="left").reset_index(drop=True)
    meta["block"] = owner["poly_id"].map(block_of).to_numpy()

    print(f"  fitting {len(px):,} pixel-series x2 (global/local anchored) ...")
    feat_g = pd.concat([meta, C.fit_anchored(raw - g_ref[None, :], groups)], axis=1)
    feat_l = pd.concat([meta, C.fit_anchored(raw - lr_arr, groups)], axis=1)
    return feat_g, feat_l


# ---------------------------------------------------------------------------
# leave-block-out gate calibration + classification
# ---------------------------------------------------------------------------

def calibrate_and_classify(feat: pd.DataFrame, pctl: float):
    """feat needs: {ref_role|role}, block, sen_slope, mk_p, sd. Returns
    (trajectory labels aligned to feat.index, {block: (lo, hi)}, pooled (lo,hi))."""
    trend = C.condition_trend()
    role_col = "ref_role" if "ref_role" in feat.columns else "role"
    good = feat[feat[role_col] == "good"]

    pooled_gate = trend.calibrate_slope_gate(good["sen_slope"], pctl)
    gates = {}
    out = pd.Series(index=feat.index, dtype=object)
    for block, idx in feat.groupby("block", dropna=False).groups.items():
        left_out = good.loc[good["block"] != block, "sen_slope"]
        try:
            gate = trend.calibrate_slope_gate(left_out, pctl)
        except ValueError as exc:
            print(f"  ! block {block}: {exc} -- falling back to the pooled gate")
            gate = pooled_gate
        gates[str(block)] = gate
        out.loc[idx] = trend.classify_trend(
            feat.loc[idx], alpha=0.05, sd_stable=0.30, min_slope=0.0, gate=gate
        ).to_numpy()
    return out, gates, pooled_gate


def report_grain(name: str, feat_g: pd.DataFrame, feat_l: pd.DataFrame, pctl: float) -> dict:
    role_col = "ref_role" if "ref_role" in feat_g.columns else "role"
    out = {}
    print(f"\n--- {name}, {pctl:g}% FPR per direction ---")
    for scope, feat in [("global", feat_g), ("local", feat_l)]:
        labels, gates, pooled = calibrate_and_classify(feat, pctl)
        feat = feat.assign(trajectory_gated=labels)
        ct = pd.crosstab(feat[role_col], feat["trajectory_gated"])
        print(f"\n{scope}-anchored, gate={pctl:g}%:")
        print(ct.to_string())
        gate_vals = np.array(list(gates.values()))
        print(f"  pooled gate (declining_below, improving_above) = "
              f"({pooled[0]:+.4f}, {pooled[1]:+.4f}); per-block leave-one-out "
              f"range: lo [{gate_vals[:,0].min():+.4f}, {gate_vals[:,0].max():+.4f}], "
              f"hi [{gate_vals[:,1].min():+.4f}, {gate_vals[:,1].max():+.4f}]")
        for role in ["bad", "unlabelled", "good"]:
            sub = feat[feat[role_col] == role]
            if not len(sub):
                continue
            rates = sub["trajectory_gated"].value_counts(normalize=True).to_dict()
            print(f"    {role}: " + ", ".join(f"{k}={v:.1%}" for k, v in rates.items()))
        out[scope] = {
            "crosstab": ct.to_dict(),
            "pooled_gate": pooled,
            "per_block_gates": {k: list(v) for k, v in gates.items()},
            "rates_by_role": {
                role: feat.loc[feat[role_col] == role, "trajectory_gated"]
                     .value_counts(normalize=True).to_dict()
                for role in feat[role_col].dropna().unique()
            },
        }
        if scope == "local":
            out["_feat_local_labelled"] = feat  # stashed for the cross-method redo below
    return out


# ---------------------------------------------------------------------------
# redo cross-method comparison for ABANDONED stands, at the primary 2% gate
# ---------------------------------------------------------------------------

def redo_cross_method_abandoned(stand_feat_local_labelled: pd.DataFrame,
                                pixel_feat_local_labelled: pd.DataFrame, pctl: float):
    print(f"\n" + "=" * 78)
    print(f"CROSS-METHOD COMPARISON, ABANDONED STANDS, LOCAL-ANCHORED, "
          f"{pctl:g}% NATURAL-NULL GATE")
    print("=" * 78)
    stand = stand_feat_local_labelled
    stand = stand.assign(stand_id=C.strip_layer_prefix(stand["poly_id"]))
    stand = stand[stand["ref_role"] == "unlabelled"]

    base = C.load_baseline_with_mapping()
    agg = base.groupby("stand_id").agg(
        frac_traj_class_1=("trajectory_class", lambda s: float((s == 1).mean())),
        mean_gpp_slope=("gpp_slope", "mean"), mean_svh_slope=("svh_slope", "mean"),
    ).reset_index()
    m = stand.merge(agg, on="stand_id", how="inner")
    new_improving = (m["trajectory_gated"] == "improving")
    old_mostly = (m["frac_traj_class_1"] >= 0.5)
    agree = float((new_improving == old_mostly).mean())
    kappa = float(cohen_kappa_score(new_improving, old_mostly)) if new_improving.nunique() > 1 else float("nan")
    print(f"stand grain (n={len(m)}, abandoned only): new-'improving'"
          f"(local-anchored, {pctl:g}% gate) vs old-'mostly recovering': "
          f"agreement={agree:.3f}, kappa={kappa:.3f}")
    r_gpp = _corr(m["sen_slope"], m["mean_gpp_slope"],
                 f"gated sen_slope (local, {pctl:g}%) vs existing mean gpp_slope")
    r_svh = _corr(m["sen_slope"], m["mean_svh_slope"],
                 f"gated sen_slope (local, {pctl:g}%) vs existing mean svh_slope")

    match = C.build_pixel_match()
    base_r = base.rename(columns={"sen_slope": "existing_sen_slope"})
    bm = match.merge(base_r, on=["pixel_id_existing", "stand_id"], how="left")
    px = pixel_feat_local_labelled.rename(columns={"pixel_id": "nearest_pixel_id"})
    px = px[px["role"] == "unlabelled"]
    mm = bm.merge(px[["nearest_pixel_id", "trajectory_gated", "sen_slope"]],
                 on="nearest_pixel_id", how="left")
    ct = pd.crosstab(mm["trajectory_gated"], mm["trajectory_class_label"])
    print(f"\npixel grain (n={len(mm):,}, abandoned only) new (gated) "
          "trajectory x existing raster class:")
    print(ct.to_string())
    r_gpp_px = _corr(mm["sen_slope"], mm["gpp_slope"],
                     f"pixel: gated sen_slope (local, {pctl:g}%) vs existing gpp_slope")
    r_svh_px = _corr(mm["sen_slope"], mm["svh_slope"],
                     f"pixel: gated sen_slope (local, {pctl:g}%) vs existing svh_slope")

    return {
        "stand": {"n": int(len(m)), "agreement": agree, "kappa": kappa,
                  "corr_vs_gpp_slope": r_gpp, "corr_vs_svh_slope": r_svh},
        "pixel": {"n": int(len(mm)), "crosstab": ct.to_dict(),
                  "corr_vs_gpp_slope": r_gpp_px, "corr_vs_svh_slope": r_svh_px},
    }


def plot_rates(stand_results: dict):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    variants = ["raw\n(phase 1,\nno gate)", "2% gate\n(local-anchored)", "5% gate\n(local-anchored)"]
    imp = [0.260,
          stand_results[2.0]["local"]["rates_by_role"].get("bad", {}).get("improving", 0.0),
          stand_results[5.0]["local"]["rates_by_role"].get("bad", {}).get("improving", 0.0)]
    dec = [0.0,
          stand_results[2.0]["local"]["rates_by_role"].get("bad", {}).get("declining", 0.0),
          stand_results[5.0]["local"]["rates_by_role"].get("bad", {}).get("declining", 0.0)]
    x = np.arange(len(variants)); w = 0.35
    ax.bar(x - w / 2, imp, w, label="improving")
    ax.bar(x + w / 2, dec, w, label="declining")
    ax.set_xticks(x); ax.set_xticklabels(variants)
    ax.set_ylabel("share of cultivated (dårlig) stands")
    ax.set_title("Natural-null calibrated gate vs raw p-value rule\n(cultivated stands)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03c_cultivated_rates_gated.png", dpi=150)
    plt.close(fig)


def main():
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    polygons = C.stand_centroids()
    g_ref = C.global_reference()
    neigh = C.local_neighbours(polygons)
    l_ref = C.local_reference(polygons, neigh)

    print("\nrefitting anchored Theil-Sen/Mann-Kendall (stand grain) ...")
    sfg, sfl = stand_feat(polygons, g_ref, l_ref)
    print("refitting anchored Theil-Sen/Mann-Kendall (pixel grain) ...")
    pfg, pfl = pixel_feat(polygons, g_ref, l_ref)

    stand_results, pixel_results = {}, {}
    stashed_stand_local, stashed_pixel_local = {}, {}
    for pctl in FPR_LEVELS:
        r = report_grain("STAND GRAIN", sfg, sfl, pctl)
        stashed_stand_local[pctl] = r.pop("_feat_local_labelled")
        stand_results[pctl] = r
        r = report_grain("PIXEL GRAIN", pfg, pfl, pctl)
        stashed_pixel_local[pctl] = r.pop("_feat_local_labelled")
        pixel_results[pctl] = r

    RESULTS["stand"] = stand_results
    RESULTS["pixel"] = pixel_results

    cross = {}
    for pctl in FPR_LEVELS:
        cross[pctl] = redo_cross_method_abandoned(
            stashed_stand_local[pctl], stashed_pixel_local[pctl], pctl)
    RESULTS["cross_method_abandoned"] = cross

    plot_rates(stand_results)

    RESULTS_JSON.write_text(json.dumps(RESULTS, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
