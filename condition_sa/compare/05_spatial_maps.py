#!/usr/bin/env python
"""Analysis 5 -- spatial: side-by-side maps of new stand DoR and existing
recovery_score over the AOI, a disagreement map, and (optional) Moran's I of
the disagreement residual.

GUARDED: needs outputs/data/condition.parquet AND outputs/data/polygons_geo.parquet
(both from the 04_condition.py stage onward -- polygons_geo.parquet already
exists, but this script is gated on condition.parquet too since the map's
whole point is the new DoR). Exits cleanly if condition.parquet is missing.

Restricted to the 375 unlabelled (abandoned-field) stands -- the layer both
methods can be compared over (good/bad reference stands have no existing-
method recovery_score to map against). Existing recovery_score is aggregated
to each stand's mean over its mapped baseline points (327 of 375 stands have
>=1); stands with none are left uncoloured on the existing-method panel.

Disagreement = rank(new dor_global) - rank(recovery_score_mean), both ranked
0-1 (percentile) over the 327 comparable stands, plotted as a diverging map:
stands where the new method ranks a stand relatively better/worse than the
existing method's rank of the same stand.

Writes compare/figures/05_*.png and compare/results_05_spatial.json.

Run:  ~/.pixi/envs/geo/python.exe compare/05_spatial_maps.py [--year latest] [--scope global]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import geopandas as gpd
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_JSON = C.COMPARE / "results_05_spatial.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="latest")
    ap.add_argument("--scope", choices=["local", "global"], default="global",
                    help="global is the fairer map here -- local can be "
                         "no_data for stands with no donor within 50 km "
                         "(pipeline/README.md §4 rule 1)")
    ap.add_argument("--morans-i", action="store_true",
                    help="also compute a KNN Moran's I of the disagreement "
                         "residual (common.knn_morans_i -- hand-rolled, no "
                         "esda/libpysal in this env; indicative only)")
    args = ap.parse_args()

    if not C.CONDITION.exists():
        raise SystemExit(
            f"{C.CONDITION} does not exist yet -- 04_condition.py has not "
            "finished. Re-run once it lands.")
    C.require(C.POLYGONS_GEO)
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    cond = pd.read_parquet(C.CONDITION)
    year = int(cond["year"].max()) if args.year == "latest" else int(args.year)
    stands = cond[(cond["year"] == year) & (cond["ref_role"] == "unlabelled")].copy()
    stands["stand_id"] = C.strip_layer_prefix(stands["poly_id"])

    geo = gpd.read_parquet(C.POLYGONS_GEO)
    geo = geo.assign(stand_id=C.strip_layer_prefix(geo["poly_id"]))
    geo = geo[geo["stand_id"].isin(stands["stand_id"])]

    base = C.load_baseline_with_mapping()
    rec = base.groupby("stand_id")["recovery_score"].mean().rename("recovery_score_mean")

    g = geo.merge(stands[["stand_id", f"dor_{args.scope}"]], on="stand_id", how="left") \
           .merge(rec, on="stand_id", how="left")
    g_comp = g.dropna(subset=[f"dor_{args.scope}", "recovery_score_mean"]).copy()
    print(f"{len(geo)} unlabelled stand polygons, {len(g_comp)} with both a "
          f"new dor_{args.scope} and an existing recovery_score to map "
          f"(year={year})")

    if g_comp.crs is not None and g_comp.crs.to_epsg() != 4326:
        g_comp_wgs = g_comp.to_crs(4326)
        g_wgs = g.to_crs(4326)
    else:
        g_comp_wgs, g_wgs = g_comp, g

    # ---- panel 1: new stand DoR ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    g_wgs.plot(column=f"dor_{args.scope}", ax=axes[0], legend=True, cmap="RdYlGn",
              missing_kwds={"color": "lightgrey", "label": "no data"}, markersize=6)
    axes[0].set_title(f"New: dor_{args.scope} (year {year})")
    g_wgs.plot(column="recovery_score_mean", ax=axes[1], legend=True, cmap="RdYlGn",
              missing_kwds={"color": "lightgrey", "label": "no existing point"}, markersize=6)
    axes[1].set_title("Existing: recovery_score (stand mean of mapped points)")
    for ax in axes:
        ax.set_xlabel("lon"); ax.set_ylabel("lat")
    fig.suptitle(f"Abandoned-field stands, bioregion 30 (n={len(geo)})")
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"05_side_by_side_{args.scope}_{year}.png", dpi=150)
    plt.close(fig)

    # ---- panel 2: disagreement --------------------------------------------
    g_comp_wgs["rank_new"] = g_comp_wgs[f"dor_{args.scope}"].rank(pct=True)
    g_comp_wgs["rank_existing"] = g_comp_wgs["recovery_score_mean"].rank(pct=True)
    g_comp_wgs["disagreement"] = g_comp_wgs["rank_new"] - g_comp_wgs["rank_existing"]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    vmax = float(np.abs(g_comp_wgs["disagreement"]).max())
    g_comp_wgs.plot(column="disagreement", ax=ax, legend=True, cmap="RdBu",
                    vmin=-vmax, vmax=vmax, markersize=10)
    ax.set_title("Disagreement: percentile-rank(new dor) - percentile-rank(existing recovery_score)\n"
                "blue = new method ranks it worse than existing does; red = better")
    ax.set_xlabel("lon"); ax.set_ylabel("lat")
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"05_disagreement_{args.scope}_{year}.png", dpi=150)
    plt.close(fig)

    results = {
        "year": year, "scope": args.scope,
        "n_stands_total": int(len(geo)), "n_stands_compared": int(len(g_comp)),
        "disagreement_summary": g_comp_wgs["disagreement"].describe().to_dict(),
        "corr_new_dor_vs_existing_recovery_score": C.corr_report(
            g_comp_wgs[f"dor_{args.scope}"], g_comp_wgs["recovery_score_mean"],
            "spatial-panel dor vs recovery_score (should match analysis 2's number)"),
    }

    if args.morans_i:
        cent = g_comp.geometry.centroid
        I, z = C.knn_morans_i(g_comp_wgs["disagreement"].to_numpy(),
                              cent.x.to_numpy(), cent.y.to_numpy(), k=8)
        print(f"\nKNN Moran's I of the disagreement residual (k=8): I={I:.3f}, z~{z:.2f}")
        results["morans_i_disagreement"] = {"I": I, "z_approx": z, "k": 8}

    RESULTS_JSON.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
