# Workflow scripts

The scripts that make every number, figure and map layer in the article, grouped by stage. Run them from the
repository root with `pixi run python workflow/<folder>/<script>.py`, or run a whole stage with the pixi task in
the "Task" column. The docstring at the top of each script gives its inputs, outputs and run command.

Data folders (see [`common/paths.py`](common/paths.py)):

| Folder | What it holds |
|---|---|
| `data/external/` | inputs made outside this workflow: rasters (bioregions, NIAPS, 30 m grid) and the GPP / vegetation-height series |
| `data/extracted/` | AlphaEarth embeddings and point lists written by `inputs/` |
| `data/points/` | the analysis tables: national sample with roles, embeddings per year, NIAPS flags, expert test points |
| `results/` | every table and JSON summary the article reports (committed reference values), `figures/`, `map_layers/`, `tuning/` |

## common/ — shared modules (imported, not run)

| Module | What it does |
|---|---|
| [paths.py](common/paths.py) | Where inputs and results live; `load_script()` imports another workflow script |
| [shared.py](common/shared.py) | Embeddings, whitening, k-nearest distances, metrics and data loading |
| [scorer.py](common/scorer.py) | The deployed condition score: reference pool, three contrast pools, DoR, settings (`CONFIGS["v3_k25"]`) |
| [pools.py](common/pools.py) | Bioregion cores and adjacency; the adjacent-bioregion contrast pool; k-nearest distances with the 3 km exclusion |
| [spline.py](common/spline.py) | Monotone spline that rescales the DoR to 0–1 for map display (Supplementary Note S3) |
| [expert_metrics.py](common/expert_metrics.py) | Class-pair AUCs of the expert thicket classes and their paired cell bootstrap |

## 1. inputs/ — build the inputs (network; most steps need Earth Engine or Source Cooperative)

| Script | What it does |
|---|---|
| [gpp_height_series.py](inputs/gpp_height_series.py) | Annual GPP and short-vegetation height 2000–2022 for every old-field pixel (Earth Engine) |
| [trajectory_raster.py](inputs/trajectory_raster.py) | The 30 m trajectory-class raster; its grid is the grid of the map layers |
| [bioregion_ids.py](inputs/bioregion_ids.py), [niaps_filter.py](inputs/niaps_filter.py) | Bioregion id and NIAPS invasive-alien flag of every old-field pixel |
| [oldfield_points.py](inputs/oldfield_points.py) | One point per old-field pixel, with bioregion and NIAPS |
| [oldfield_embeddings.py](inputs/oldfield_embeddings.py) | AlphaEarth embeddings 2017–2025 of every old-field pixel |
| [oldfield_refill_tiles.py](inputs/oldfield_refill_tiles.py), [..._round2.py](inputs/oldfield_refill_tiles_round2.py) | Re-extract the GPP / height tiles the first extraction left empty |
| [oldfield_refill_merge.py](inputs/oldfield_refill_merge.py), [..._round2.py](inputs/oldfield_refill_merge_round2.py) | Merge the re-extracted tiles into the old-field inputs |
| [oldfield_distance.py](inputs/oldfield_distance.py) | Distance from every sample point to the nearest old-field pixel (old-field buffer) |
| [sample_points.py](inputs/sample_points.py) | The national sample of untransformed and converted points |
| [sample_round_plan.py](inputs/sample_round_plan.py), [sample_round_raster_candidates.py](inputs/sample_round_raster_candidates.py), [sample_round_embeddings.py](inputs/sample_round_embeddings.py) | Plan, draw and extract the adaptive sample rounds that fill small bioregions |
| [embeddings_extract.py](inputs/embeddings_extract.py) | Shared AlphaEarth reader used by the extraction steps |
| [sample_table.py](inputs/sample_table.py), [sample_table_merge_rounds.py](inputs/sample_table_merge_rounds.py) | The analysis table of the national sample (embeddings, stability) and its merge with the sample rounds |
| [thicket_plot_points.py](inputs/thicket_plot_points.py) | The thicket plot and expert points table |
| [embeddings_by_year.py](inputs/embeddings_by_year.py) | One year's embeddings for every point, so other years can be scored |
| [natural_criteria_grid.py](inputs/natural_criteria_grid.py), [natural_criteria_all.py](inputs/natural_criteria_all.py), [natural_criteria_apply.py](inputs/natural_criteria_apply.py) | Untransformed-point criteria (Table 1, criteria 1–3) of every sample point and the point roles that follow from them |
| [niaps_national_points.py](inputs/niaps_national_points.py), [niaps_thicket_points.py](inputs/niaps_thicket_points.py) | NIAPS flags at the sample points and the thicket points |
| [driver_covariates.py](inputs/driver_covariates.py), [driver_covariates_chelsa_gem.py](inputs/driver_covariates_chelsa_gem.py) | Landscape, climate and slope covariates of the cells that hold old fields (driver analysis) |
| [dem_covariates_albany.py](inputs/dem_covariates_albany.py) | Terrain covariates of the Albany Thicket points (check of k and of bioregion-wide vs local references) |

## 2. scoring/ — condition scores (tasks `scores` and `scores-sensitivity`)

| Script | What it does |
|---|---|
| [score_points.py](scoring/score_points.py) | DoR with bioregion-wide references for the national sample and every old-field pixel; knots of the map rescaling |
| [score_oldfields.py](scoring/score_oldfields.py) | DoR, 95% uncertainty interval and condition class of every old-field pixel (bioregion-wide and local references) |

## 3. trends/ — trajectories (task `trends`)

| Script | What it does |
|---|---|
| [trends_mann_kendall.py](trends/trends_mann_kendall.py) | Mann–Kendall test and Theil–Sen slope of GPP and short-vegetation height, and the seven trajectory classes behind the six trajectory groups (used in the article and maps) |
| [trends_hamed_rao.py](trends/trends_hamed_rao.py) | The same test with a correction for serial autocorrelation (Hamed–Rao; sensitivity analysis) |

## 4. evaluation/ — how well the score works (tasks `evaluate`, `evaluate-expert`)

| Script | What it does |
|---|---|
| [crossval_bioregions.py](evaluation/crossval_bioregions.py) | Out-of-fold separation of untransformed from converted points in every bioregion (k-NNDM folds, TWCV weights) |
| [nested_auc_by_bioregion.py](evaluation/nested_auc_by_bioregion.py) | Per-bioregion AUCs from the outer folds of the nested cross-validation |
| [expert_points.py](evaluation/expert_points.py) | Agreement with the expert thicket condition classes (needs the non-public expert points) |
| [expert_vs_objectives.py](evaluation/expert_vs_objectives.py) | Expert agreement against the tuning objectives across the tuned settings |
| [expert_decomposition.py](evaluation/expert_decomposition.py) | Which part of the DoR ranks the expert classes: distance to the reference points and to each contrast pool (Fig. S4; needs the expert points) |

## tuning/ — choice of the settings (separate environment `tuning/optenv`; logs in `results/tuning/nested_v3/`)

| Script | What it does |
|---|---|
| [nested_search.py](tuning/nested_search.py) | Nested spatial cross-validation with multi-objective Bayesian optimisation (the run that chose the settings) |
| [select_setting.py](tuning/select_setting.py) | The pre-stated rule applied to all data (its pick was the earlier `nested_inv` setting) |
| [select_setting_invaded_decisive.py](tuning/select_setting_invaded_decisive.py) | The rule (invaded AUC and decisive share, equal weight) that the deployed `v3_k25` setting came from, with a nested estimate |
| [optimiser.py](tuning/optimiser.py) | The BoTorch optimiser loop |
| [evaluator.py](tuning/evaluator.py) | Scores one setting on the folds; extends [evaluator_decisive.py](tuning/evaluator_decisive.py) → [evaluator_fast.py](tuning/evaluator_fast.py) → [evaluator_base.py](tuning/evaluator_base.py) |
| [stage1_bioregion.py](tuning/stage1_bioregion.py), [stage2_local.py](tuning/stage2_local.py), [stage2_inputs.py](tuning/stage2_inputs.py) | Evaluation building blocks for bioregion-wide and local references |
| [twcv_weights.py](tuning/twcv_weights.py) | Target-weighted cross-validation weights of the field plots |
| [auc_by_bioregion.py](tuning/auc_by_bioregion.py), [nested_auc_outer.py](tuning/nested_auc_outer.py) | Per-bioregion AUCs with cell-bootstrap intervals, all data and outer folds |

## 5. numbers/ — the article's numbers and tables (task `numbers`)

| Script | What it does |
|---|---|
| [headline_numbers.py](numbers/headline_numbers.py) | Condition shares, areas and trajectory groups (`results/headline_numbers.json`) |
| [trend_condition_matrix.py](numbers/trend_condition_matrix.py), [matrix_checks.py](numbers/matrix_checks.py) | Trajectory group crossed with condition class, and its checks |
| [population_table.py](numbers/population_table.py) | Population accounting per bioregion |
| [ecology_summaries.py](numbers/ecology_summaries.py) | Which bioregions and biomes do well or badly; invasion status |
| [drivers.py](numbers/drivers.py) | Post-hoc landscape and climate drivers of old-field condition |
| [table_s1.py](numbers/table_s1.py), [supp_tables_markdown.py](numbers/supp_tables_markdown.py), [supp_tables_csv.py](numbers/supp_tables_csv.py) | Table S1 and the summary tables behind Figs S1, S8 and S9 (`results/supp_tables/`, CSV and Markdown; their file numbers are those of an earlier draft) |

## sensitivity/ — checks of the method's choices

| Script | What it does |
|---|---|
| [national_sensitivity.py](sensitivity/national_sensitivity.py) | National condition shares under each sensitivity setting (part of task `numbers`) |
| [sensitivity_table.py](sensitivity/sensitivity_table.py) | Extra rows of the sensitivity table behind Fig. S9 (reads the `scores` runs made with `DOR_*` settings) |
| [exclusion_radius.py](sensitivity/exclusion_radius.py), [spatial_autocorrelation.py](sensitivity/spatial_autocorrelation.py) | Why reference and contrast points within 3 km are ignored (the 3 km exclusion zone) |
| [k_and_scope.py](sensitivity/k_and_scope.py) | Number of neighbours k, and bioregion-wide vs local references |
| [decision_checks.py](sensitivity/decision_checks.py), [thicket_plot_checks.py](sensitivity/thicket_plot_checks.py) | The same checks in more bioregions and on the thicket plots |
| [lowest_contrast_pool.py](sensitivity/lowest_contrast_pool.py) | Which contrast pool gives the lowest DoR |
| [trend_within_bioregion.py](sensitivity/trend_within_bioregion.py) | Is the weak link between trajectory and condition an effect of mixing biomes? |
| [spline_invariance.py](sensitivity/spline_invariance.py) | Does the map rescaling change any decision? (check only; its figure is not in the article) |
| [small_fields_near_buffer.py](sensitivity/small_fields_near_buffer.py), [..._2km.py](sensitivity/small_fields_near_buffer_2km.py) | How many small old-field patches the old-field buffer would also cover |

## 6. figures/ — figures (task `figures`; output in `results/figures/`)

| Script | What it does |
|---|---|
| [main_figures.py](figures/main_figures.py) | Main figures (extent, trends, condition, matrix) and the shared plot style |
| [fig_workflow.py](figures/fig_workflow.py) | Workflow figure |
| [fig_validation.py](figures/fig_validation.py) | Validation figure: separation per bioregion and the expert panel |
| [fig_example_sites.py](figures/fig_example_sites.py), [example_imagery.py](figures/example_imagery.py), [wayback.py](figures/wayback.py) | Example sites on dated imagery (run `example_imagery.py` with `-e gee` first) |
| [fig_reference_selection.py](figures/fig_reference_selection.py) | How reference and contrast points are chosen (Fig. S3; also the README figure) |
| [supp_figures.py](figures/supp_figures.py), [supp_charts.py](figures/supp_charts.py) | Supplementary figures; the charts of the summary tables in `results/supp_tables/` (Figs S1, S8, S9) |
| [fig_expert_decomposition.py](figures/fig_expert_decomposition.py) | Parts of the DoR against the expert classes (Fig. S4; task `evaluate-expert`) |
| [number_figures.py](figures/number_figures.py) | Copies every figure to `results/figures/article/` under its article number (last step of `figures`) |
| [fig_expert_correlation.py](figures/fig_expert_correlation.py) | Expert agreement against the tuning objectives |

## 7. maps/ — map layers (task `maps`)

| Script | What it does |
|---|---|
| [export_layers.py](maps/export_layers.py) | The three 2022 Cloud-Optimised GeoTIFFs, their README, the Earth Engine snippet `gee_snippet.js` and a check against the article's numbers |
| [app_stats.py](maps/app_stats.py), [agg_layers.py](maps/agg_layers.py), [hex_layers.py](maps/hex_layers.py) | Region statistics, the ~2.7 km summary layer and the 25 km hexagons of the explorer app |
| [build_app.py](maps/build_app.py) | The Earth Engine explorer app `gee_load.js`, from [gee_app_template.js](maps/gee_app_template.js) and the region statistics |

## Settings that select variants

Environment variables change what the scoring scripts compute, for the sensitivity analyses: `DOR_CONFIG`
(scoring configuration, default `v3_k25`), `DOR_ALL_NATURALS`, `DOR_NOADJ`, `DOR_CUT`, `DOR_NO_OLDRULE`,
`DOR_NEAR`, `DOR_INV_REF`, `DOR_GRID_FULL`, `DOR_REPORT_SCOPE`, and `DOR_RUST=0` (numpy path
instead of the Rust kernels). `DOR_TEST=<bioregion>` scores one bioregion only, for a quick check.

`pixi run scores-sensitivity` makes the three runs that stage 5 reads (`DOR_ALL_NATURALS=1`, `DOR_NO_OLDRULE=1` and both).
The other rows of the sensitivity table behind Fig. S9 (`results/extra_sensitivity.json`, committed) need four more 2022 runs of
`scoring/score_oldfields.py`, one each with `DOR_NOADJ=1`, `DOR_CUT=0.01`, `DOR_CUT=0.02` and `DOR_INV_REF=1`,
followed by `sensitivity/sensitivity_table.py`. The `DOR_INV_REF=1` row is kept in the JSON but is not
plotted in Fig. S9. Fig. S7 is drawn by `numbers/drivers.py` (stage 5) and Fig. S5 is a drawn diagram
(`docs/figures/figS5_nested_cv.png`).
