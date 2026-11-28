# Compare: NINA condition pipeline (SA pilot) vs existing RECOVER results

Working dir: C:\Users\geethen.singh\projects\postdoc2\code\condition_sa
Python: C:\Users\geethen.singh\.pixi\envs\geo\python.exe
Write only inside compare/ (scripts, figures under compare/figures/, report compare/COMPARISON.md). Append progress to STATUS.md as `YYYY-MM-DD HH:MM [sonnet-compare] ...`.

## Inputs
New method (read CHANGES_SA.md and pipeline/README.md §1 first):
- outputs/data/condition.parquet (per stand, both scopes local/global, intervals, class), pixel_condition.parquet (per 10 m pixel-year DoR), trajectory.parquet (per stand), trajectory_pixels.parquet, threshold.json, condition_combined.csv, polygons.parquet
- outputs/tif/* (10 m rasters), outputs/condition_results.gpkg, 05_validate log in logs/
- data/sa_stands.gpkg (roles: unlabelled = abandoned fields; god = natural refs; dårlig = cultivated)
- data/stand_pixelid_mapping.parquet — existing 30 m points (lat/lon) inside each abandoned stand
Existing method:
- compare/baseline_existing.parquet + baseline_existing_README.md (recovery_score and components, trajectory_classification_30m class, sparse sen_slope/mk). pixel_id is NOT a unique key — join on lat/lon / spatial only. HCAS has no coverage here.

## Analyses (abandoned-field stands, bioregion 30, unless stated)
1. Pixel level: sample the new 10 m DoR (2022 year, and 2017–2025 mean; local and global scopes) at each existing 30 m point (nearest / 3x3 mean — state choice). Spearman + Pearson vs recovery_score and vs c_eco_sim, c_local_sim, composite_gpp, composite_svh, gpp_slope, svh_slope. Scatter/hexbin plots.
2. Stand level: aggregate existing metrics per stand (mean/median of points), correlate with stand DoR; agreement of condition classes (new class vs recovery_score terciles / any threshold the existing work uses — check code/scripts/analysis for thresholds); confusion matrix + Cohen's kappa.
3. Trajectory: new trajectory class (pixel and stand) vs existing trajectory_classification_30m class (read its .json legend in code/data). Cross-tab, agreement for improving vs declining/stable. Also Theil–Sen slope correlation where sen_slope available (sparse; report n).
4. Sanity/validity of the new method in SA: DoR distributions for natural vs cultivated vs abandoned stands (expect abandoned in between); AUC natural vs cultivated; note that 26% of cultivated stands were classed "improving" (104/400) — investigate (crop cycles? greening?), and that `declining` is ~absent (no Hansen calibration, p-value fallback). Also compare with how recovery_score separates the same natural/cultivated points if possible (existing refs: ref_samples_eco*.parquet in ../data with 2022 embeddings — optional).
5. Spatial: side-by-side maps of new stand DoR and existing recovery_score over the AOI; map of disagreement. Moran's I of residuals optional.
6. Differences in concept: time window (AEF 2017–2025 vs GPP/SVH 2000–2022 + 2022 embedding), references (both use natural refs; new adds transformed end-member), resolution (10 m vs 30 m).

## Deliverable
compare/COMPARISON.md: headline findings first (5–8 bullets with numbers), then methods, tables, figure links, caveats, recommendations (is the NINA method a credible alternative/complement for SA abandoned land? what would need changing?). Final message: those headline findings + file paths.
