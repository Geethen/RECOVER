# v8 scripts

Index of the analysis scripts in this folder, grouped by paper stage (README.md, "Reproduce the paper"). The
docstring at the top of each script gives its inputs, outputs and run command. Scripts under "Exploratory or
superseded" are kept for the research history; the paper does not need them.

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

## Exploratory or superseded (research history)

| Script | What it does |
|---|---|
| 00_prep.py | (no docstring) |
| 00b_sample_niaps.py | Sample NIAPS binary 30m raster at point locations from meta.parquet. |
| 00c_prep_national.py | (no docstring) |
| 01_selection.py | Label-free selection of intact references across scorers and scopes. |
| 02_stability.py | Tests how much kNN ratio and centroid line depend on reference identity and count. |
| 03_fewlabels.py | Tests how many labelled plots it takes to pick good national references. |
| 04_mapping.py | Evaluates moving from ranking to a 3-class map and honest best label-free model. |
| 05_round3.py | Tests a second natural bad end and label-free self-training. |
| 05b_controls.py | Controls requested by round-2 reviews. |
| 06_report_data.py | Collects v8 results into one JSON file for report page. |
| 07_build_report.py | Builds HTML report from template and results data. |
| 08_good_vs_bad.py | Tests if thicket reference rules help national natural-vs-cropland separation across bioregions. |
| 09_two_stage_thicket.py | Tests reference recommendation on thicket plots. |
| 09b_other_bioregions_thicket.py | Tests natural points of other bioregions as a bad end on thicket plots. |
| 10_reference_only.py | Reference-only condition score without a converted end-member. |
| 11_frozen_test.py | Tests frozen methods on an untouched test set. |
| 14_sampling.py | Evaluates axis and DoR scores under various reference-sampling options from prior research. |
| 14b_ring_subset.py | Re-scores global pools on the own-ring bad pool subset for direct comparison. |
| 15_good_vs_bad_terms.py | Tests which end of the DoR limits thicket ranking. |
| 16_niaps_by_type.py | AUCs per thicket type with NIAPS-flagged naturals moved to bad end. |
| 17_niaps_replace_bad.py | Tests bad pool replaced entirely by NIAPS-flagged naturals without converted points. |
| 18_niaps_plus_other.py | Tests bad pool of NIAPS-flagged and other-bioregion naturals with unflagged good naturals. |
| 19_niaps_core.py | Tests core NIAPS points (3x3 window flagged) as the bad end across thicket types. |
| 20_autoresearch.py | Searches for label-free reference design ranking thicket condition better than current DoR. |
| 21_autoresearch2.py | Second search round exploring a wider label-free design space. |
| 22_crop_calibrated.py | Stable-vegetation threshold calibrated on cropland inter-annual change. |
| 23_crop_calibrated_national.py | Tests cropland-calibrated stable good pool design in every bioregion. |
| 24_niaps_weights.py | Evaluates cropland-calibrated good pool against converted and adjacent naturals with core NIAPS weights. |
| 26_year_embeddings.py | Extracts one year of AlphaEarth embeddings for all sample points to score other years. |
| 27_expert_years.py | Evaluates deployed v8 score in 2022 and 2025 against thicket expert labels. |
| 28_score_abandoned.py | Computes deployed condition score for all abandoned pixels and national sample controls. |
| 29_abandoned_report.py | Summaries and figures of final deployed score over abandoned pixels. |
| 31_trajectory_box.py | Condition score of abandoned pixels by trajectory class, invasion status, and controls. |
| 32_separability.py | Analyzes why categories score alike and explores score variants that separate them. |
| 33_rescale.py | Explores two ways to rescale converted-land score to a 0 to 1 scale. |
| 34_env_covariates.py | Samples environmental covariates from Google Earth Engine for HCAS-style benchmarking. |
| 35_hcas.py | Applies ClassicHCAS benchmarking to AlphaEarth embeddings against v8 score. |
| 36_dem_partial.py | Tests muting elevation in AlphaEarth embeddings before condition scoring in Albany Thicket. |
| 36a_dem_covariates.py | Samples Copernicus GLO-30 terrain covariates for bioregion 20 points from GEE. |
| 38_thicket_type_calibration.py | Tests if deployed score benefits from calibration per thicket type instead of national curve. |
| 39_cogs.py | Exports national condition, change, and trajectory as eight small COGs. |
| 40_local_ring_coverage.py | Checks coverage distance required for local reference ring. |
| 43_paper_checks.py | Checks on trajectory-by-state matrix. |
| 46_paper_workflow.py | Workflow schematic for paper showing processing chain and outputs. |
| 49_paper_robustness.py | Robustness analysis of the improving but still poor headline finding. |
| 52_niaps_window_test.py | Compares pixel center versus 3x3 window for NIAPS invasion flag. |
| 54_aggregation_test.py | Tests how the three bad-pool DoRs should be combined. |
| 55_aggregation_cv.py | Selects bad-pool aggregation method without using expert test points. |
| 56_persistence_benchmark.py | Investigates whether the persistence benchmark is circular. |
| 59_efg_units.py | Tests whether ecological functional group (EFG) units perform better than bioregions. |
| 62_contrast_separation.py | Out-of-fold separation of reference from each contrast pool. |
| 64_no_oldfield_rule.py | Evaluates reference pools without the 3 km old-field rule for Discussion comparison. |
| 66_spatial_autocorr.py | Analyzes spatial autocorrelation supporting the 3 km exclusion buffer. |
| 68_geo_nearest.py | Tests geographic nearest neighbours instead of embedding neighbours. |
| 69_update_values.py | Recomputes values not refreshed by the 6 November rerun. |
| 72_grid_full_shares.py | Compares national and bioregion condition shares between deployed run and strict grid-point filtering. |
| 76_expert_on_oldfields.py | Counts how many thicket expert points and training plots intersect old fields. |
| 76_near_scope.py | Comparison of two hybrid reference scope rules combining local rings with bioregion fallback. |
| 78_stability_mechanism.py | Investigates why the reference stability rule improves performance. |
| iav_by_condition.py | Calculates inter-annual embedding variability by expert condition class to test stability criteria. |
| wayback_fetch.py | Fetches dated very-high-resolution Esri World Imagery Wayback tiles. |
| bo/agg_check.py | Combination-rule check for Supplementary Methods S8. |
| bo/agg_check_v3.py | Evaluates pooling aggregation functions at deployed setting v3_k25 across 30 bioregions. |
| bo/bo_driver.py | Multi-objective Bayesian optimization driver for v8 scoring stages. |
| bo/boot_rule_eval.py | Evaluates bootstrap-rule picks and k profile at full-data pick. |
| bo/boot_rule_inv.py | Tests whether bootstrap-equivalence selection rule favors larger k. |
| bo/check_followups.py | Follow-up diagnostic checks from review. |
| bo/check_inv_distance.py | Tests whether invaded-AUC gain of old-field buffer is a geographic artifact. |
| bo/contam_curve.py | Diagnostic curve evaluating exclusion radius for national hybrid score. |
| bo/crit1_compare.py | Compares all-data values of deployed setting against new pick after criterion-1 fix. |
| bo/crit1_eval_numbers.py | Calculates per-bioregion out-of-fold AUCs for manuscript 3.6 after criterion-1 fix. |
| bo/crit1_k_profile.py | Evaluates k profiles across values from 5 to 50 for top candidates after criterion-1 fix. |
| bo/crit1_old3.py | (no docstring) |
| bo/crit1_top10.py | Finds top 10 feasible configurations from runs/nested_crit1 by invaded AUC. |
| bo/dec_noise_check.py | Checks bootstrap noise and k profile of decisive share at deployed settings before nested_dec. |
| bo/dor_halfwidth_k.py | Evaluates width of per-point DoR 95% interval versus k. |
| bo/expert_corr_groups.py | Tests robustness of expert-M correlations across subgroups and leave-one-fold-out splits. |
| bo/export_dashboard.py | Flattens optimization trials JSONL into rows for tracking dashboard. |
| bo/fig5a_eval.py | Evaluates untransformed vs cropland AUC with bootstrap intervals at deployed settings. |
| bo/fig5a_nested_outer.py | Per-bioregion nested outer-fold AUCs for Fig. 5a. |
| bo/geo_eval.py | Evaluates geographic instead of embedding neighbours out of fold across bioregions. |
| bo/grid_full_check.py | Evaluates deployed setting comparing default grid points against strict V8_GRID_FULL filtering. |
| bo/local_nested_eval.py | Evaluator for nested tuning of local-scope DoR. |
| bo/local_nested_select.py | Nested selection and report for local-scope DoR tuning. |
| bo/near_halfwidth.py | Precision tie-break measuring median interval half-width and IQR for near-best configurations. |
| bo/nested_dec_compare.py | Compares outer-fold metrics and all-data picks between nested_dec, nested_crit1, and deployed settings. |
| bo/nested_dec_pick.py | All-data configuration selection across 31 bioregions for runs/nested_dec. |
| bo/nested_driver.py | Five-fold nested multi-objective Bayesian optimization driver for bioregion score. |
| bo/nested_driver_dec.py | Nested optimization run incorporating decisive share as a fifth objective. |
| bo/nested_driver_final.py | Final nested cross-validation run producing reported performance estimate and deployed settings. |
| bo/nested_driver_inv.py | Nested optimization run enforcing rule that mapped invaded points are never references. |
| bo/nested_driver_v2.py | Second nested optimization run with TWCV weighting and wider parameter ranges. |
| bo/nested_eval.py | Evaluator for nested optimization of bioregion-scope score. |
| bo/nested_eval_dec.py | Evaluator extending nested_eval_fast to calculate decisive share. |
| bo/nested_eval_fast.py | Fast evaluator for nested optimization reproducing nested_eval with less work. |
| bo/nested_final_pick.py | Pre-stated selection rule on all data across 31 bioregions for runs/nested_final. |
| bo/nested_final_snap_eval.py | (no docstring) |
| bo/nested_inv_near_dump.py | Dumps near-best configurations within 0.005 of best invaded AUC for precision tie-breaking. |
| bo/nested_inv_pick.py | Pre-stated selection rule across all 31 bioregions for runs/nested_inv configurations. |
| bo/nested_inv_relaxed_dump.py | Dumps configurations meeting relaxed accuracy thresholds for precision tie-breaking. |
| bo/nested_inv_snap_eval.py | (no docstring) |
| bo/nested_inv_top_dump.py | Dumps top 16 configurations by full-data invaded AUC for precision tie-break analysis. |
| bo/nested_v3_compare.py | Compares outer-fold metrics and all-data picks between nested_v3, nested_dec, nested_crit1, and deployed settings. |
| bo/plot_twcv_weights.py | Calculates target-weighted cross-validation weights for field calibration plots. |
| bo/profile_old_cut.py | Profiles sensitivity to old-field exclusion buffer and reference stability cut around deployed settings. |
| bo/rescore.py | Re-scores finished optimization run after an objective definition changes without re-running evaluator. |
| bo/stage1_eval.py | Evaluates Stage 1 bioregion-scope score for hyperparameter optimization. |
| bo/stage2_eval.py | Evaluates Stage 2 local scores for hyperparameter optimization. |
| bo/stage2_prep.py | Prepares inputs for stage 2 optimization and runs 1 km cell rule diagnostic. |
| bo/test_local_nested.py | Verifies accuracy and numerical equivalence of local_nested_eval.py against reference implementations. |
| bo/test_nested_dec.py | Verifies that nested_eval_dec reproduces nested_eval_fast exactly. |
| bo/test_nested_fast.py | Checks nested_eval_fast against reference nested_eval. |
| bo/test_nested_v3.py | Checks nested_eval_v3 against nested_eval_dec. |
| bo/test_no_inv_ref.py | Verifies correct behavior of the no_inv_ref flag. |
| bo/top_defensibility.py | Defensibility table reporting accuracy, coverage, and interval precision for top candidate configurations. |
| bo/whiten_check.py | Tests effect of embedding covariance whitening shrinkage (0.525 vs 1.0 unwhitened vs 0.2). |
| bo/whiten_check_crit1.py | Reruns embedding whitening shrinkage check after criterion-1 fix comparing shrunk vs unwhitened embeddings. |
| bo/whiten_check_v3.py | Evaluates whitening shrinkage at deployed setting v3_k25 comparing shrink 0.625 against unwhitened cosine. |
