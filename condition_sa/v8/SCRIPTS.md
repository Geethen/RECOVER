# v8 scripts

Index of the analysis scripts in this folder, grouped by paper stage (README.md, "Reproduce the article"). The
docstring at the top of each script gives its inputs, outputs and run command. The last table lists older scripts
that the paper scripts still need; everything else from the research history is on the `research` branch.

## Shared modules

| Script | What it does |
|---|---|
| deploy.py | The v8 condition score as a reusable scorer: one model per (bioregion, year). |
| lib.py | Which natural points make good intact references, and which scorer separates best. |
| hcas_calib.py | Monotone Hermite spline calibration curve through knots, linear beyond end knots, clipped to [0, 1]. |

## Data preparation

| Script | What it does |
|---|---|
| 00d_merge_sample2.py | Merges the national sample rounds into data/national_points_v2 / v3 and the NIAPS tables (`python v8/00d_merge_sample2.py 1`, then `2`). |
| 12_other_cores.py | Uses natural points from cores of other bioregions as a bad end-member. |
| 13_niaps_bad.py | Moves natural points flagged by NIAPS (invasive alien plants) to bad end. |
| 58_old_field_distance.py | Computes distance from every reference-sample point to nearest old-field pixel. |
| 59a_vegtype_points.py | Extracts VegMap L5 vegetation type of every national sample point and SBAPP plot. |

## Deployed score

| Script | What it does |
|---|---|
| 37_v8_final.py | Final deployed score for every abandoned pixel and national sample control points. |
| 41_v8_local.py | Local-ring and bioregion condition score for every abandoned pixel, with a 95% interval. |

## Trajectories

| Script | What it does |
|---|---|
| 30_trajectory_gpp_svh.py | Assigns GPP and vegetation-height trajectory classes to every abandoned pixel. |
| 50_trajectory_hamed_rao.py | Computes Stage 1 trajectory using serial-correlation-aware trend tests. |

## Evaluation and tuning (incl. bo/)

| Script | What it does |
|---|---|
| 25_deploy_all_bioregions.py | Deployed score in every bioregion evaluated with k-NNDM folds and target-weighted weights. |
| bo/expert_corr.py | Evaluates expert M correlation with sub-objectives across nested_v3 parameter settings. |
| bo/expert_corr_fig.py | Figure showing expert M against sub-objectives across nested_v3 settings. |
| bo/fig5a_nested_v3.py | Computes per-bioregion nested outer-fold AUCs for deployed setting. |
| bo/nested_driver_v3.py | Driver for the third nested multi-objective Bayesian optimization run. |
| bo/nested_eval_v3.py | Evaluator for the third nested Bayesian optimization run. |
| bo/nested_v3_invdec.py | Nested evaluation ranking settings on invaded AUC and decisive share with equal weight. |
| bo/nested_v3_pick.py | All-data configuration selection across all 30 bioregions for the third nested run. |

## Manuscript numbers and tables

| Script | What it does |
|---|---|
| 57_hybrid_scope.py | Headline condition shares, areas and trend-group results for the manuscript (results/paper_hybrid.json); reported scope = bioregion. |
| 42_paper_matrix.py | Trajectory-by-state matrix crossing Stage 1 trends with Stage 2 condition classes. |
| 51_paper_population.py | Generates population accounting supplementary table for manuscript. |
| 61_ecology_summaries.py | Ecological summaries comparing bioregions, biome trend-condition patterns, and invasion status for Discussion. |
| 63a_driver_covariates.py | Landscape and climate covariates of 1 km cells holding old fields for driver analysis. |
| 63b_driver_covariates_chelsa_gem15.py | Extracts CHELSA climate and GEM-15 slope covariates for old-field driver cells. |
| 63_drivers.py | Post-hoc driver analysis investigating environmental and landscape predictors of old-field condition. |
| 65_exclusion_radius.py | Sensitivity analysis testing reference exclusion radii below 3 km around scored points. |
| 67_k_and_scope.py | Evaluates choice of k nearest references and reference scope after 3 km exclusion. |
| 70_national_sensitivity.py | Calculates national condition shares under each sensitivity analysis setting. |
| 71_table_s1.py | Generates Table S1 with one row per bioregion containing old fields. |
| 72_supp_tables_md.py | Formats Tables S1 through S4 into Markdown for manuscript text. |
| 73_trend_within_bioregion.py | Tests whether weak trend-condition relationship is an artifact of biome mixing. |
| 74_decision_checks.py | Decision checks across multiple bioregions making existing methodological choices defensible. |
| 75_extra_sensitivity.py | Computes Table S2 sensitivity rows for parameter choices and decision defenses. |
| 77_figS_reference_selection.py | Supplementary figure illustrating decision rules for selecting reference and contrast points. |
| 79_s3_thicket_deployed.py | Supplementary Methods S3 checks on thicket plots using deployed model. |
| 80_lowest_subscore.py | Determines which contrast pool gives lowest sub-score for Supplementary Methods S3. |
| 82_spline_invariance.py | Tests whether HCAS spline calibration alters method ranking decisions. |
| 83a_supp_chart_tables.py | Exports Tables S1 through S4 as CSV for supplementary charts. |
| 83_supp_charts.py | Generates supplementary charts visualizing data from Tables S1 through S4. |

## Figures

| Script | What it does |
|---|---|
| 44_paper_figures.py | Generates main figures for the manuscript in journal publication format. |
| 45_paper_fig5.py | Figure evaluating accuracy of bioregion-scope condition score across bioregions. |
| 47_paper_supp.py | Generates supplementary figures matching publication journal style. |
| 53_paper_workflow_v2.py | Generates Figure 1 four-panel workflow diagram in two rows. |
| 48_paper_fig1_combined.py | Combined Figure 1 option with workflow schematic, extent map, and biome area. |
| 60a_example_imagery.py | Fetches high-resolution Wayback imagery and Landsat composites for worked-example figure. |
| 60_paper_fig_example.py | Worked-example figure showing contrasting condition trajectories on dated imagery. |

## Map layers

| Script | What it does |
|---|---|
| 84_gee_layers.py | Exports final 2022 condition and trajectory layers as multi-band COGs for GEE. |

## Older scripts the paper scripts still need

These scripts produce an input of a paper script or are imported by one. Their own analyses are not reported in the
article.

| Script | What it does |
|---|---|
| 00_prep.py | (no docstring) |
| 00c_prep_national.py | (no docstring) |
| 01_selection.py | Label-free selection of intact references across scorers and scopes. |
| 08_good_vs_bad.py | Tests if thicket reference rules help national natural-vs-cropland separation across bioregions. |
| 10_reference_only.py | Reference-only condition score without a converted end-member. |
| 11_frozen_test.py | Tests frozen methods on an untouched test set. |
| 20_autoresearch.py | Searches for label-free reference design ranking thicket condition better than current DoR. |
| 26_year_embeddings.py | Extracts one year of AlphaEarth embeddings for all sample points to score other years. |
| 27_expert_years.py | Evaluates deployed v8 score in 2022 and 2025 against thicket expert labels. |
| 36a_dem_covariates.py | Samples Copernicus GLO-30 terrain covariates for bioregion 20 points from GEE. |
| 43_paper_checks.py | Checks on trajectory-by-state matrix. |
| 46_paper_workflow.py | Workflow schematic for paper showing processing chain and outputs. |
| 66_spatial_autocorr.py | Analyzes spatial autocorrelation supporting the 3 km exclusion buffer. |
| wayback_fetch.py | Fetches dated very-high-resolution Esri World Imagery Wayback tiles. |
| bo/bo_driver.py | Multi-objective Bayesian optimization driver for v8 scoring stages. |
| bo/fig5a_eval.py | Evaluates untransformed vs cropland AUC with bootstrap intervals at deployed settings. |
| bo/fig5a_nested_outer.py | Per-bioregion nested outer-fold AUCs for Fig. 5a. |
| bo/nested_eval.py | Evaluator for nested optimization of bioregion-scope score. |
| bo/nested_eval_dec.py | Evaluator extending nested_eval_fast to calculate decisive share. |
| bo/nested_eval_fast.py | Fast evaluator for nested optimization reproducing nested_eval with less work. |
| bo/plot_twcv_weights.py | Calculates target-weighted cross-validation weights for field calibration plots. |
| bo/stage1_eval.py | Evaluates Stage 1 bioregion-scope score for hyperparameter optimization. |
| bo/stage2_eval.py | Evaluates Stage 2 local scores for hyperparameter optimization. |
| bo/stage2_prep.py | Prepares inputs for stage 2 optimization and runs 1 km cell rule diagnostic. |

## Removed from this branch

Exploratory rounds, superseded configurations and earlier tuning runs are on the `research` branch, with their
documentation (`V8_SUMMARY.md`, `FINDINGS.md`). Use it to trace how a decision was made.
