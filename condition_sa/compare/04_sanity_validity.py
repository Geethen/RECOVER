#!/usr/bin/env python
"""Analysis 4 -- sanity/validity of the new method in SA.

GUARDED: needs outputs/data/condition.parquet AND pixel_condition.parquet
(04_condition.py). Exits cleanly if they are not there yet.

  * DoR distributions for natural (good) vs cultivated (bad) vs abandoned
    (unlabelled) stands, both scopes, at --year (default: the latest year,
    since this is a check on the SCORE's construction, not a time-matched
    comparison against the existing method). Abandoned land is expected to
    fall BETWEEN natural and cultivated.
  * AUC natural vs cultivated, stand grain (dor_local/dor_global) and pixel
    grain -- this reproduces 05_validate.py's own check 2, but restricted to
    god/dårlig and printed here for a self-contained comparison note. If
    05_validate.py's own printed log is available under logs/, prefer ITS
    number for the headline (it uses the correct block-bootstrap CI; this
    script's AUC is a plain point estimate for a quick cross-check only).
  * The already-completed trajectory investigation (26% cultivated
    "improving", near-absent "declining") lives in
    compare/03_trajectory_comparison.py / results_03_trajectory.json --
    referenced here, not recomputed.
  * OPTIONAL, not implemented by default (see `--with-ref-samples`): compare
    how recovery_score separates the same natural/cultivated LOCATIONS using
    ../data/ref_samples_eco*.parquet's 2022 embeddings. This needs matching
    ref_samples rows to the god/dårlig stand polygons (they are the same
    natural-reference pipeline the `god` stands were built from, per
    CHANGES_SA.md §1, so `god` stands ARE a subset of ref_samples natural==1;
    `dårlig` stands are NOT in ref_samples at all -- they come from
    nlc2022_7class==5 instead, so this comparison can only be done on the
    natural side, which limits how informative it is). Stubbed with a clear
    TODO rather than half-built, per the brief's own "optional... if
    possible".

Writes compare/figures/04_*.png and compare/results_04_sanity.json.

Run:  ~/.pixi/envs/geo/python.exe compare/04_sanity_validity.py [--year latest]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_JSON = C.COMPARE / "results_04_sanity.json"
ROLE_ORDER = ["good", "unlabelled", "bad"]
ROLE_LABEL = {"good": "good (natural)", "unlabelled": "unlabelled (abandoned)",
             "bad": "dårlig (cultivated)"}


def _auc(scores: pd.Series, role: pd.Series) -> dict:
    """AUC for 'good' scoring higher than 'bad' (natural should score higher
    than cultivated on DoR); drops rows with either a NaN score or a role
    outside {good, bad}."""
    m = role.isin(["good", "bad"]) & scores.notna()
    y = (role[m] == "good").astype(int)
    s = scores[m]
    if y.nunique() < 2 or len(y) < 10:
        return {"n": int(m.sum()), "auc": None}
    return {"n": int(m.sum()), "auc": float(roc_auc_score(y, s))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="latest",
                    help="'latest' (default) or an explicit AEF year")
    ap.add_argument("--with-ref-samples", action="store_true",
                    help="attempt the optional ref_samples_eco* recovery_score "
                         "cross-check (natural side only; see docstring). Not "
                         "implemented -- raises NotImplementedError so this "
                         "isn't silently a no-op if someone reaches for it")
    args = ap.parse_args()

    if not (C.CONDITION.exists() and C.PIXEL_CONDITION.exists()):
        raise SystemExit(
            f"{C.CONDITION} / {C.PIXEL_CONDITION} do not exist yet -- "
            "04_condition.py has not finished. Re-run once it lands.")
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    cond = pd.read_parquet(C.CONDITION)
    year = int(cond["year"].max()) if args.year == "latest" else int(args.year)
    stands = cond[cond["year"] == year].copy()
    stands["role_order"] = pd.Categorical(stands["ref_role"], ROLE_ORDER, ordered=True)

    pix = pd.read_parquet(C.PIXEL_CONDITION, columns=[
        "poly_id", "year", "ref_role", "dor_local", "dor_global"])
    pix = pix[pix["year"] == year]

    results = {"year": year, "stand": {}, "pixel": {}}

    print(f"=== stand-grain DoR distribution by role, year={year} ===")
    for scope in ("local", "global"):
        desc = stands.groupby("ref_role", observed=True)[f"dor_{scope}"].describe()
        desc = desc.reindex(ROLE_ORDER)
        print(f"\ndor_{scope}:")
        print(desc.to_string())
        med = desc["50%"]
        ordered = bool(med.get("good", np.nan) > med.get("unlabelled", np.nan) > med.get("bad", np.nan))
        print(f"  median ordering good > unlabelled > bad? {ordered} "
              f"(good={med.get('good'):.4f}, unlabelled={med.get('unlabelled'):.4f}, "
              f"bad={med.get('bad'):.4f})" if med.notna().all() else "  (some role missing)")
        auc_stand = _auc(stands[f"dor_{scope}"], stands["ref_role"])
        print(f"  AUC natural(good) vs cultivated(bad), stand grain: {auc_stand}")
        results["stand"][scope] = {
            "describe_by_role": desc.to_dict(orient="index"),
            "median_ordered_good_gt_unlab_gt_bad": ordered,
            "auc_good_vs_bad": auc_stand,
        }

        fig, ax = plt.subplots(figsize=(6, 4.5))
        data = [stands.loc[stands["ref_role"] == r, f"dor_{scope}"].dropna() for r in ROLE_ORDER]
        ax.boxplot(data, tick_labels=[ROLE_LABEL[r] for r in ROLE_ORDER], showmeans=True)
        ax.set_ylabel(f"dor_{scope}")
        ax.set_title(f"Stand-grain dor_{scope} by role, year={year}\n"
                     f"AUC(good vs bad)={auc_stand.get('auc')}")
        fig.tight_layout()
        fig.savefig(C.FIGURES / f"04_dor_{scope}_by_role_stand_{year}.png", dpi=150)
        plt.close(fig)

    print(f"\n=== pixel-grain DoR distribution by role, year={year} ===")
    for scope in ("local", "global"):
        desc = pix.groupby("ref_role", observed=True)[f"dor_{scope}"].describe().reindex(ROLE_ORDER)
        print(f"\ndor_{scope}:")
        print(desc.to_string())
        auc_pix = _auc(pix[f"dor_{scope}"], pix["ref_role"])
        print(f"  AUC natural(good) vs cultivated(bad), pixel grain: {auc_pix}")
        results["pixel"][scope] = {
            "describe_by_role": desc.to_dict(orient="index"),
            "auc_good_vs_bad": auc_pix,
        }

    print("\nSee compare/results_03_trajectory.json for the 26% cultivated-"
          "'improving' investigation and the near-absent 'declining' class "
          "(already completed in phase 1, before condition() outputs existed).")
    results["trajectory_investigation"] = "see results_03_trajectory.json"

    if args.with_ref_samples:
        raise NotImplementedError(
            "the optional ref_samples_eco* recovery_score cross-check is not "
            "implemented -- see this script's module docstring for why "
            "(natural-side only: 'good' stands are literally a subset of "
            "ref_samples natural==1 per CHANGES_SA.md; 'dårlig' stands are "
            "not in ref_samples at all, so a true 2-sided AUC comparison "
            "cannot be reconstructed this way, only a 1-sided sanity check "
            "on the natural cloud's own recovery_score spread). Implement "
            "by loading ../data/ref_samples_eco*.parquet (bioregion_id==30, "
            "natural==1), spatial-joining to the same 'good' stand polygons "
            "in data/sa_stands.gpkg, and comparing recovery_score's within-"
            "natural-cloud spread to dor_local/dor_global's within-'good' "
            "spread as a rough proxy for relative discriminative sharpness.")

    RESULTS_JSON.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
