Task: build a baseline table of the EXISTING South African results for a pilot AOI, so they can later be compared with a new method's outputs. Do NOT modify any existing file; write only inside condition_sa/compare/.

AOI: lat -32.5..-32.0, lon 28.5..29.0, bioregion_id 30.
Python: C:\Users\geethen.singh\.pixi\envs\geo\python.exe (duckdb, pandas, geopandas, rasterio available).

Sources (in code/data unless noted):
- recovery_scores_bio30.parquet (and recovery_scores_eco*.parquet if they add pixels in the AOI): per-pixel recovery_score and components (gpp_slope, svh_slope, a_*/b_*/c_* percentiles, c_eco_sim, c_local_sim, composite_gpp, composite_svh, niaps). Note pixel_id duplicates exist (same pixel, different c_* values) - investigate and document how you deduplicate.
- benchmarked_condition.parquet: HCAS_score, comp_dep, *_diff (lon/lat columns).
- trajectory_analysis_results.parquet: sen_slope, mk_z, mk_p_value, cluster.
- trajectory_classification_30m.tif (+ .json legend) : trajectory class raster - sample at pixel coords.
- reference_departure_with_intervals.parquet if it has coordinates.
Read scripts/analysis/batch_recovery_degree.py, scripts/analysis/select_benchmark_sites.py, scripts/ml/trajectory_classifier.py, BENCHMARKING_STEPS_v2.md, DOC_TRAJECTORY_ANALYSIS.md to understand what each metric means and its direction (higher = better/closer to natural?).

Outputs:
1. condition_sa/compare/baseline_existing.parquet - one row per unique recovering 30 m pixel in the AOI: pixel_id, latitude, longitude, plus all the metrics above (joined on pixel_id where possible, else nearest point within 20 m; record join method/coverage). 
2. condition_sa/compare/baseline_existing_README.md - for each column: source file, meaning, direction, units/range, what time period it reflects (e.g. GPP 2000-2022, embedding 2022), coverage (% non-null in AOI), and summary stats. Also note which existing metrics are conceptually closest to (a) a "degree of recovery" condition score from embedding kNN distances to natural vs transformed references, and (b) a per-pixel trend/trajectory class from Theil-Sen + Mann-Kendall.
3. Append progress lines to condition_sa/STATUS.md as `YYYY-MM-DD HH:MM [agy-baseline] message` at start, at key steps, and at finish.
Be efficient: use duckdb with lat/lon filters rather than loading whole files (one input is 3.5 GB).
