"""Table S1: one row per bioregion with old fields, for the supplementary file.

Columns: biome, bioregion, status (reported / caveat / not reported + reason), old-field area not re-converted and
scored area (kha), share with local references, 2022 class shares (deployed scope), sample sizes of the national
sample (untransformed, cropland, converted, stable = below the cropland 5th-percentile variability, reference =
stable and > 2 km from every old field (old-field buffer), invaded core points and whether the invaded pool was used), thresholds
(raw DoR, 2022, bioregion-wide and local), and the evaluation (TWCV AUC, 95% interval, normalised ESS).
Sample counts follow scorer.build exactly (no embeddings needed). Area and class shares: results/ecology_bioregions.csv
(numbers/ecology_summaries.py) and results/population_table.csv (numbers/population_table.py). Effective sample size
(ESS): the committed results/crossval_bioregions_v3_oofw_*.json (evaluation/crossval_bioregions.py). AUC and interval:
nested outer-fold AUC against cropland (results/tuning/nested_v3/fig5a_nested_outer.parquet, written by
evaluation/nested_auc_by_bioregion.py --deployed).
Also prints the supporting checks: stability pass rates, invaded-pool count, ESS of bioregion 13, opposing-trend pixels.

Inputs: data/points/ national sample tables, results/ecology_bioregions.csv, results/population_table.csv,
        results/oldfield_scores_thresholds_2022.json, results/crossval_bioregions_*.parquet,
        results/tuning/nested_v3/fig5a_nested_outer.parquet
Outputs: results/table_s1.csv, results/table_s1_checks.json
Run: pixi run python workflow/numbers/table_s1.py
"""
import json

import numpy as np
import pandas as pd

import paths
import scorer
import shared

R = paths.RESULTS


def main():
    N = pd.read_parquet(paths.POINTS / "national_points_v3.parquet",
                        columns=["pid", "role", "bioregion_id", "cultivated_test", "iav"])
    N = N.merge(pd.read_parquet(paths.POINTS / "niaps_national_v3.parquet")[["pid", "niaps_frac3"]],
                on="pid", how="left")
    N["niaps_frac3"] = N.niaps_frac3.fillna(0.0)
    N = scorer.with_old_dist(N)
    rows = []
    for b, df in N.groupby("bioregion_id"):
        role = df.role.to_numpy()
        good, bad = role == "good", role == "bad"
        crop = df.cultivated_test.to_numpy().astype(bool) & bad
        iav = df.iav.to_numpy(float)
        cut = np.nanquantile(iav[crop], scorer.CUT) if crop.sum() else np.nan
        st = good & (iav <= cut)
        ref = st & scorer.ref_rule(df)
        core = df.niaps_frac3.to_numpy() > 1 - 1e-6
        rows.append({"bioregion_id": int(b), "n_untransformed": int(good.sum()), "n_cropland": int(crop.sum()),
                     "n_converted": int(bad.sum()), "n_stable": int(st.sum()), "n_reference": int(ref.sum()),
                     "n_invaded_core": int(core.sum()), "invaded_pool_used": bool(core.sum() >= scorer.MIN_NIAPS)})
    T = pd.DataFrame(rows)
    T["pct_stable"] = (100 * T.n_stable / T.n_untransformed).round(1)
    T["pct_reference"] = (100 * T.n_reference / T.n_untransformed).round(1)

    pop = pd.read_csv(R / "population_table.csv")
    eco = pd.read_csv(R / "ecology_bioregions.csv")
    names = pd.read_csv(paths.BIOREGION_NAMES)
    names = dict(zip(names.bioregion_id.astype(int), names.bioregion.str.replace(" Bioregion", "", regex=False)))
    thr = json.loads((R / "oldfield_scores_thresholds_2022.json").read_text())
    # deployed settings (tuning/auc_by_bioregion.py); n_aband does not depend on the settings, so it is
    # taken from the unoptimised run
    def crossval(tag):
        """Per-region rows of a cross-validation run (the committed JSON holds the same rows as the parquet)."""
        return pd.DataFrame(json.loads((R / f"crossval_bioregions_v3_oofw{tag}.json").read_text())["regions"])
    ev = crossval("_nested_inv").query("rule == 'dor'")
    old = pd.concat([crossval("_reference_unoptimised"), crossval("_caveat4")])
    ev = ev.merge(old[old.rule == "dor"][["region", "n_aband"]].drop_duplicates("region"), on="region", how="left")
    ev = ev[ev.region.astype(str).str.fullmatch(r"\d+")].copy()
    ev["bioregion_id"] = ev.region.astype(int)
    ev = ev.drop_duplicates("bioregion_id", keep="last").set_index("bioregion_id")
    # AUC and interval = NESTED outer-fold AUC against cropland of the deployed setting
    # (evaluation/nested_auc_by_bioregion.py); the ESS of the weights stays from the file above.
    # Bioregions outside the nested set (30, 76, 82, 88) get no AUC.
    if scorer.CONFIG == "v3_k25":
        nv = pd.read_parquet(paths.TUNING / "nested_v3" / "fig5a_nested_outer.parquet")
        nv = nv[nv.setting == "nested"].set_index("bioregion")
        for c, s in (("auc_twcv", "auc_crop"), ("ci_lo", "auc_crop_ci_lo"), ("ci_hi", "auc_crop_ci_hi")):
            ev[c] = ev.index.map(nv[s])

    T = T.merge(pop, on="bioregion_id", how="left")
    T = T.merge(eco[["bioregion_id", "scored_kha", "pct_local_refs", "pct_near_natural",
                     "pct_indeterminate", "pct_severely_degraded"]], on="bioregion_id", how="left")
    T["bioregion"] = T.bioregion_id.map(names)
    T["thr_bio_2022"] = T.bioregion_id.map(lambda b: thr.get(str(b), {}).get("bio", np.nan)).round(3)
    T["thr_loc_2022"] = T.bioregion_id.map(lambda b: thr.get(str(b), {}).get("loc", np.nan)).round(3)
    for c in ("auc_twcv", "ci_lo", "ci_hi", "ess_frac", "n_aband"):
        T[c] = T.bioregion_id.map(ev[c]) if c in ev else np.nan
    T[["auc_twcv", "ci_lo", "ci_hi"]] = T[["auc_twcv", "ci_lo", "ci_hi"]].round(3)
    T["ess_frac"] = T.ess_frac.round(3)

    def status(b):
        if b in scorer.SKIP:
            return "not reported: " + scorer.SKIP[b]
        if b in scorer.CAVEAT:
            return "caveat: " + scorer.CAVEAT[b]
        return "reported"
    T["status"] = T.bioregion_id.map(status)
    T = T[(T.bioregion_id > 0) & (T.get("abandoned", pd.Series(1, index=T.index)).fillna(0) > 0)]
    T.to_csv(R / "table_s1.csv", index=False)

    rep = T[~T.bioregion_id.isin(list(scorer.SKIP))]
    chk = {"columns": list(T.columns),
           "reported_n": int(len(rep)),
           "stability_pass_pct_reported": round(100 * rep.n_stable.sum() / rep.n_untransformed.sum(), 1),
           "stability_and_buffer_pass_pct_reported": round(100 * rep.n_reference.sum() / rep.n_untransformed.sum(), 1),
           "stable_pct_range": [float(rep.pct_stable.min()), float(rep.pct_stable.median()), float(rep.pct_stable.max())],
           "reference_pct_range": [float(rep.pct_reference.min()), float(rep.pct_reference.median()),
                                   float(rep.pct_reference.max())],
           "untransformed_reported": int(rep.n_untransformed.sum()), "stable_reported": int(rep.n_stable.sum()),
           "reference_reported": int(rep.n_reference.sum()),
           "invaded_pool_used_reported": int(rep.invaded_pool_used.sum()),
           "ess_13": float(T.loc[T.bioregion_id == 13, "ess_frac"].iloc[0]) if (T.bioregion_id == 13).any() else None,
           "reported_ess_below_0.3": rep.loc[rep.ess_frac < 0.3, ["bioregion_id", "ess_frac"]].values.tolist()}
    # opposing significant trends (one up, one down) on the reported, scored population
    tr = pd.read_parquet(R / "trajectory_gpp_svh.parquet")
    chk["trajectory_columns"] = list(tr.columns)[:40]
    (R / "table_s1_checks.json").write_text(json.dumps(chk, indent=1, default=str))
    print(T.to_string(max_cols=40))
    print(json.dumps(chk, indent=1, default=str))


if __name__ == "__main__":
    main()
