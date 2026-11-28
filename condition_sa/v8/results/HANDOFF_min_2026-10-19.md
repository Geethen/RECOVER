# Hand-off: switch of the condition score from mean to minimum (2026-10-19)

Everything below is in `code/condition_sa/v8/` unless noted. The manuscript draft is the Claude Doc
"Ecological Indicators manuscript — working draft"; it has NOT been edited yet.

## What changed in the method

- The three distance ratios (converted land, adjacent-bioregion naturals, NIAPS invaded stands) are now combined
  by their **minimum** instead of their arithmetic mean: a pixel is only as good as its closest failure mode.
  Chosen by the rule in `55_aggregation_cv.py` (results in `results/aggregation_cv.json`); the fuzzy-OR variant
  the user suggested was tested and rejected (`results/aggregation_cv_orbad.json`: training J -0.027 / -0.019).
- The 95% interval of each pixel now resamples **all four reference pools** (stable naturals, converted,
  adjacent, NIAPS). Before, the adjacent and NIAPS pools were held fixed, which under the minimum made intervals
  too narrow where those terms win.
- The 0-1 bioregion score uses knots refitted on the minimum score (`results/v8_final_calibration_<year>.json`,
  identical to `x_values_bio` in `results/v8_local_calibration_<year>.json`).
- The aggregation code: `deploy.py` (`AGG = "min"`, `combine`), `41_v8_local.py`, `25_deploy_all_bioregions.py`.

## Where the results are

- **Proposed Results text, old -> new number table, and the list of other places to change:**
  `results/results_min_2026-10-19.md` (corrected after two independent reviews; use this, not earlier numbers).
- Result files: `results/paper_matrix.json`, `paper_robustness.json`, `paper_transitions.json`,
  `paper_checks.json`, `paper_population*.csv`, `expert_years.json`, `hcas_2025.json`,
  `deploy_all_bioregions_v3_oofw_reference_unoptimised.parquet/.json`,
  `../national/data/aef/thicket/rank_rf_vs_v8.json`.
- Figures (regenerated, PNG + PDF): `figures/paper/` — fig1_extent, fig1_combined, fig1a_workflow,
  fig2_trajectory, fig3_condition_2022/2025, fig4_matrix_2022, fig5_validation, figS1-S7.
  The images in the draft are the old ones and must be replaced.
- Per-pixel outputs: `results/v8_local/` (main; columns `dor_bio`, `cls_bio`, `v8_bio` = minimum; `_mean` and
  `_harm` columns for comparison; per-term distances `m_*`), `results/v8_local_noniaps/`, `results/v8_local_allnat/`.
- Mean-era outputs (for any before/after statement): `results/_mean_2026-10-19/`.

## Headline change the text must carry

Improving land (216 kha, uninvaded, GPP and/or height up): **48% severely degraded, 26% indistinguishable, 26%
good** (was 62 / 20 / 18). All scored land: 56.6 / 20.7 / 22.7 (was 68 / 16 / 16). Invaded candidates are now as
often good as uninvaded ones (26%). "Most improving land is still severely degraded" no longer holds; "close to
half" does. Highlights 2-4, the abstract key numbers and both framing paragraphs carry the old numbers.

## Caveats from the reviews (keep these in the text)

1. Median AUC is over the **26** reported bioregions: 0.972 (min) vs 0.984 (all-natural pool). The draft's 0.964
   also counted the separate thicket expert-block run (27 rows); Fig. 5a now states the 26-bioregion median.
2. Two thicket metrics, one symbol M (mean of class-pair AUCs; figures say "J", not Youden's J): independent expert
   test points 0.73 / 0.71 (2022 / 2025; Fig. 5b; HCAS-style 0.51 on the same points), SBAPP reference sample
   0.72 / 0.70 against the random forest's 0.84 (Fig. 5c). Do not mix the two samples in one comparison.
3. Selection wording: the minimum passed a rule stated before the cross-validated comparison, but an earlier
   exploratory run had seen the expert test points, and the minimum is significantly worse than the mean in 9 of
   26 bioregions (better in 10). Say "passed the selection rule", not "no loss".
4. Under the minimum the NIAPS term can only lower a raw score. The no-NIAPS comparison is of class shares after
   refitting thresholds (invaded good 26% -> 31%; uninvaded improving stays 26%).
5. The out-of-fold threshold range (44-52% severely degraded) is an envelope: each bioregion at its lowest or
   highest fold threshold. Only the thresholds are held out; scores and intervals use the full reference sample.
6. Persistence compares classes, not ecological resilience. The natural-land comparison (Fig. 4c, Fig. S2, text)
   now uses naturals outside the stable reference pool: 83% of good and 75% of severely degraded kept their class.
7. In intact thicket the invasion term is the lowest ratio for 45-55% of intact expert points: dense woody old
   fields are judged by their similarity to invaded stands (Discussion).
8. Never use internal names (v8, script numbers, "deployed") in manuscript text.

## Not affected

Extent and trajectory numbers (Sections 3.1-3.2) changed only because seven failed extraction tiles were
re-extracted; they do not depend on the score.
