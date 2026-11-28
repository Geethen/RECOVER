# baseline_existing.parquet — README

Baseline table of **existing** (pre-`condition_sa`) RECOVER-pipeline outputs for the
pilot AOI, built so a new condition/trajectory method can later be compared
against it. Built by `condition_sa/compare/build_baseline.py`. Does not modify
any file outside `condition_sa/compare/`.

**AOI:** lat -32.5 .. -32.0, lon 28.5 .. 29.0 (Eastern Cape). This box spans
several bioregions; bioregion_id 30 is dominant (56,875 / 73,483 = 77.4% of
rows) but not exclusive (see "bioregion_id" below).

**Rows:** 73,483 — one row per unique **recovering** 30 m pixel found in the
AOI box across `recovery_scores_bio30.parquet`, `recovery_scores_eco16.parquet`
and `recovery_scores_eco40.parquet` (the only `recovery_scores_*.parquet`
files with any rows in this box among all 56 bio*/eco* files scanned; see
"Sources scanned" below). A "recovering" pixel here means: abandoned
agricultural land with a statistically significant (Mann-Kendall p<0.05)
**positive** Theil-Sen trend in *both* GPP and short-vegetation-height (SVH)
over 2000-2022 (per `batch_recovery_degree.py::identify_recovering_pixels`).
This table therefore contains **no** stable/degrading pixels by construction —
it is a census of the recovering subset only, not of the whole AOI.

---

## Critical data-quality finding: `pixel_id` is not a stable/unique key

The task brief flagged "pixel_id duplicates exist (same pixel, different
`c_*` values)" and asked for investigation. What was actually found is more
serious than within-file duplication:

- **`pixel_id` is reused for entirely different physical pixels, nationwide,
  even within a single ecoregion file.** Example: `pixel_id = 53648` appears
  205 times in the 3.5 GB source file `abandoned_ag_gpp_2000_2022_SA.parquet`
  spanning eco_id 16, 38, 41, 48, 81, 101, etc., at completely unrelated
  lat/lon (from -24.5 to -31.3). Even restricted to `eco_id = 16` alone it
  appears 4 times at 4 different locations (32km+ apart).
  In `recovery_scores_eco16.parquet` overall (156,685 rows) only 108,891
  values of `pixel_id` are distinct (33,822 pixel_ids are reused 2-8x).
  In `trajectory_analysis_results.parquet` (500,000 rows) only 184,518
  `pixel_id` values are distinct.
- Geographically, however, every one of `recovery_scores_bio30/eco16/eco40`
  has **zero** duplicate rows when keyed on `(round(latitude,5),
  round(longitude,5))` — i.e. each file's own rows are genuinely one-per-pixel;
  `pixel_id` is just not a usable identifier for joining or deduplicating
  *across* files (or fully within a file at country scale).
- The "same pixel, different `c_*` values" case the task anticipated **is
  real**, but it is a *cross-file* phenomenon, not a `pixel_id` collision:
  the same physical pixel is scored independently in a bioregion-stratified
  run (`recovery_scores_bio30.parquet`, natural reference = bioregion-30
  natural pixels) and an ecoregion-stratified run (`recovery_scores_eco40
  /eco16.parquet`, natural reference = that ecoregion's natural pixels).
  Confirmed by rounded-lat/lon join: **all 26,437** `bio30` pixels also
  appear in `eco40` (26,331) or `eco16` (106) with a different
  `recovery_score` (mean absolute pattern: both scores centred ~51-52,
  correlated but not identical — see `other_source_recovery_score` below).

**Deduplication decision:** identity for this table = rounded
`(latitude, longitude)` to 5 decimals (~1 m at this latitude, well inside the
30 m pixel), *not* `pixel_id`. Priority when a pixel is scored in more than
one source file: **`recovery_scores_bio30` wins** (it matches the pilot's
target bioregion-30 natural reference), otherwise whichever `eco*` file
contains it. The original `pixel_id` is kept as-supplied for traceability
only — **do not use it as a join key**, use `latitude`/`longitude` instead.
The same reasoning was applied to `trajectory_analysis_results.parquet`: it
was joined by **nearest-point spatial match**, not `pixel_id`, for the same
reliability reason (see "Join methods" below).

---

## Sources scanned and used

All 56 `data/recovery_scores_{bio,eco}*.parquet` files were queried with a
DuckDB lat/lon predicate pushdown (no full-file loads). Non-zero AOI results:

| file | rows in AOI box | unique geo-pixels added to baseline |
|---|---:|---:|
| `recovery_scores_bio30.parquet` | 26,437 | 26,437 (all, primary source) |
| `recovery_scores_eco40.parquet` | 56,734 | 30,403 (not already in bio30) |
| `recovery_scores_eco16.parquet` | 16,749 | 16,643 (not already in bio30/eco40) |
| `recovery_scores_bio11/13/15/17/20/23/29.parquet` | 105 / 353 / 10,076 / 18 / 405 / 16 / 716 | **excluded** |

Total unique pixels: **73,483**.

The seven other `recovery_scores_bio*.parquet` files (11,689 rows total) were
found to *also* have points inside the raw lat/lon box — this is expected:
bioregion polygons interdigitate, so a fixed box picks up slivers of
neighbouring bioregions' independently-scored recovering pixels. Per the task
brief, which names only `bio30` + `eco*` as sources, these other bioregions'
files were **not** folded into the baseline (they represent a different
natural-reference stratification not targeted by this pilot). This is a
scope decision, flagged here for visibility — if a fuller census of the box
regardless of bioregion is wanted later, these ~11.7k rows are the place to
start (after the same geo-dedup treatment).

`recovery_scores_eco{41,48,89,90,101,88,110,15,116,65,102,19,94,38,81,97}`
(all other ecoregions in `ALL_ECOS`) had **zero** rows in the AOI box.

---

## Join methods used for each external source

| target file | join key used | why | match rate |
|---|---|---|---|
| `trajectory_classification_30m.tif` | raster point-sample at (lat, lon) | raster, not a table — direct coordinate sampling is exact | 73,483 / 73,483 = 100% sampled (50,272 classified, 23,211 nodata/NIAPS-excluded) |
| `trajectory_analysis_results.parquet` | nearest point, ≤20 m (haversine BallTree) | `pixel_id` unreliable (500,000 rows, only 184,518 distinct ids nationally) | 1,201 / 73,483 = 1.63% (see caveat below) |
| `benchmarked_condition.parquet` | n/a — no candidates | file's own footprint stops at lat ≥ -32.57 and, at that latitude, only reaches lon ≤ 27; **zero rows exist inside this AOI box** | 0% |
| `reference_departure_with_intervals.parquet` | n/a — no candidates | same underlying dataset as above (same lat/lon extent); coordinates had to be regex-parsed out of its GeoJSON-like `geo_x` string column (`{'type': 'Point', 'coordinates': [lon, lat]}`, single-quoted, not valid JSON) — parsing worked, but 0 of its 331,115 points fall in the AOI | 0% |

**`trajectory_analysis_results.parquet` caveat:** this file is a **500,000-row
national random sample** (min/max lat -34.76/-22.92, min/max lon 16.48/32.85),
not a full census — average nationwide point spacing is roughly 1.5 km, so a
~1.6% match rate against a dense 30 m recovering-pixel grid inside one small
box is expected, not a join failure. The 1,201 matches that were found sit at
a median distance of 0.12 m (max 0.23 m) from their baseline pixel — i.e.
these are genuine exact-pixel coincidences, not fuzzy 20 m nearest-neighbour
guesses.

**`benchmarked_condition` / `reference_departure_with_intervals` caveat:**
both datasets' geographic footprint (built from `predict_reference_conditions.py`
→ `select_benchmark_sites.py`, described in `BENCHMARKING_STEPS_v2.md`) does
not extend into the southern/eastern part of the Eastern Cape covered by this
AOI (its southernmost point is lat -32.57, and at that latitude it only
reaches as far east as lon ~27, short of this AOI's 28.5-29.0 range). **All
HCAS/departure-related columns are 100% null for this AOI** — this is a
genuine coverage gap in the existing pipeline's output, not a bug in this
join. Flagging this is itself a useful finding for the comparison exercise:
the new method's AOI apparently has no existing HCAS benchmark to compare
against.

---

## Column reference

Legend for **direction**: `↑=better/more natural-like`, `↓=better`,
`n/a=no inherent direction` (identifier/context).

| column | source file | meaning | direction | units / range | time period | coverage (% non-null, AOI) |
|---|---|---|---|---|---|---|
| `pixel_id` | recovery_scores_{bio30,eco16,eco40} | pixel id as supplied by the source file | n/a | integer; **not unique** — see caveat above, do not join on this | n/a | 100% |
| `latitude`, `longitude` | " | pixel centroid, WGS84 | n/a | degrees; lat -32.4998..-32.0000, lon 28.5000..28.9999 | n/a | 100% |
| `source_file` | (derived) | which recovery_scores file this row's metric values were taken from after dedup priority (bio30 > eco40 > eco16) | n/a | one of `recovery_scores_bio30/eco16/eco40` | n/a | 100% (26,437 / 16,643 / 30,403 rows resp.) |
| `bioregion_id` | " | bioregion classification of the pixel | n/a | integer code; AOI values: 30 (56,875 rows, 77.4%), 15 (16,018), 0 (349), 13 (234), 17 (7) | n/a (static classification) | 100% |
| `eco_id` | " | WWF-style ecoregion classification of the pixel | n/a | integer code; AOI values: 40 (56,734, 77.2%), 16 (16,749, 22.8%) | n/a (static) | 100% |
| `sanlc_2022` | " | South African National Land Cover 2022 class code | n/a | 1=Natural/near-natural (513), 2=Secondary natural/revegetated (70,529 — 96%), 3=Artificial water body (17), 4=Built-up (81), 5=Cropland (2,336), 7=Plantation (7) *(codes from `data/landcover_by_cluster.csv`)* | 2022 | 100% |
| `niaps` | " | National Invasive Alien Plant Survey binary flag — 1 = pixel is in an invasive-alien-plant-affected area (per `scripts/analysis/extract_niaps_filter.py`, code comments say such pixels "are flagged for exclusion from recovery analysis" since the apparent recovery may be invasive-plant growth, not indigenous recovery) | flag; 1=caution | 0/1; 0=52,048 (70.8%), 1=21,435 (29.2%) | survey vintage not stated in code | 100% |
| `gpp_slope` | " | Theil-Sen slope of annual GPP (Global Pasture Watch uGPP 30 m product, annual sum) — this is the slope that qualified the pixel as "recovering" (positive & MK-significant) | ↑ | GPP-units/year (product's native units not confirmed in code, likely gC·m⁻²·yr⁻¹-scaled); range 2.2 to 88.8, mean 15.75 | 2000-2022 (23 annual values) | 100% |
| `svh_slope` | " | Theil-Sen slope of annual short-vegetation-height (Global Pasture Watch gsvh-30m, raw×0.1) | ↑ | m/year; range 0.045 to 2.93, mean 0.62 | 2000-2022 | 100% |
| `a_gpp_pctl`, `a_svh_pctl` | " | Metric A: percentile rank of the pixel's late-period (2018-2022) mean GPP/SVH within the ecoregion's natural-reference GPP/SVH distribution | ↑ (higher = productivity/height closer to or above natural reference) | 0-100 percentile; gpp mean 53.8, svh mean 43.8 | GPP/SVH late-period = 2018-2022; reference distribution built from natural pixels (period varies by ecoregion) | 100% |
| `b_gpp_pctl`, `b_svh_pctl`, `b_gpp_ratio`, `b_svh_ratio` | " | Metric B: pixel's late-period GPP/SVH divided by the mean of its 10 geographically-nearest natural pixels (ratio), then percentile-ranked against how natural pixels' own ratios-to-eco-mean are distributed | ↑ (ratio≈1 / high percentile = matches local natural neighbours) | ratio dimensionless (gpp 0.24-1.42, mean 0.97; svh 0.22-2.92, mean 0.91); pctl 0-100 | 2018-2022 | 100% |
| `c_eco_sim`, `c_eco_pctl` | " | Metric C(eco): cosine similarity of the pixel's 2022 AlphaEarth 64-D embedding to *all* ecoregion natural pixels' embeddings (mean), percentile-normalised against a natural-pixel baseline | ↑ | cosine sim -1..1 (observed 0.21-0.82, mean 0.74); pctl 0-100 | embedding: 2022 only | 100% |
| `c_local_sim`, `c_local_pctl` | " | Metric C(local): cosine similarity of the pixel's embedding to its own 10 geographically-nearest natural pixels (K-NN), percentile-normalised | ↑ | cosine sim (observed 0.23-0.96, mean 0.78); pctl 0-100 | embedding: 2022 | 100% |
| `composite_gpp`, `composite_svh` | " | mean of (A,B,C-eco,C-local) percentiles for GPP-side / SVH-side respectively | ↑ | 0-100; gpp mean 52.2, svh mean 50.6 | mixed (see above) | 100% |
| `recovery_score` | " | mean of `composite_gpp` and `composite_svh` — the file's overall per-pixel "degree of recovery" score | ↑ | 0-100; range 0.87-88.6, mean 51.4 | mixed | 100% |
| `dup_in_other_source` | (derived) | True if this exact geo-pixel was independently scored in more than one of bio30/eco16/eco40 | n/a | bool; True for 26,437 (35.98%) | n/a | 100% |
| `other_source_recovery_score` | (derived) | the `recovery_score` from the *other* stratification, when `dup_in_other_source` is True (i.e. bio-reference score vs eco-reference score for the same pixel) | ↑ | 0-100; range 6.2-88.8, mean 51.6 | same as recovery_score | 36.0% (only dup pixels) |
| `sen_slope` | trajectory_analysis_results.parquet | Theil-Sen slope from an independent, GPP-only (not joint GPP+SVH) MK/TS run on a 500k-point national sample | ↑ | units/year (GPP); range 3.75-54.4 | 2000-2022 (implied) | 1.63% (sparse sample, see caveat) |
| `mk_z` | " | Mann-Kendall Z statistic for that GPP trend | \|Z\| ↑ = more significant; sign ↑ = increasing | range 1.98-5.86 (all positive in this matched subset, consistent with these being recovering pixels) | 2000-2022 | 1.63% |
| `mk_p_value` | " | Mann-Kendall p-value | ↓ (lower = more significant) | 0-1; range 4.5e-9 to 0.048 | 2000-2022 | 1.63% |
| `trajectory_cluster` | " | cluster label from whatever clustering produced this specific file (value range 0-4 observed here) — **could not be matched to a semantic legend**: `cluster_summary.csv`/`landcover_by_cluster.csv` describe a *different* clustering (HDBSCAN output, values -1..7, from the full `trajectory_results.parquet` pipeline in `trajectory_classifier.py`), not this 500k-sample file. Treat as an uninterpreted label pending clarification from whoever produced `trajectory_analysis_results.parquet`. | n/a (unresolved) | integer 3 or 4 in the matched subset | n/a | 1.63% |
| `traj_join_method`, `traj_join_dist_m` | (derived) | how `sen_slope`/`mk_z`/`mk_p_value`/`trajectory_cluster` were attached: `"nearest_point_20m"` + distance in metres, or `"none"` if no candidate was within 20 m | n/a | method: none=72,282 (98.4%), nearest_point_20m=1,201 (1.6%); dist_m 0.002-0.227 m among matches | n/a | 100% (method always set) |
| `trajectory_class` | trajectory_classification_30m.tif | raster class from a full-country 30 m Mann-Kendall+Theil-Sen GPP&SVH trajectory classification (`trajectory_classification_30m.json` legend) | ↑ mostly (1=best) | 0=No data/NIAPS excluded, 1=Both recovering, 2=GPP recovering only, 3=SVH recovering only, 4=Stable, 5=GPP degrading only, 6=SVH degrading only, 7=Both degrading. **Observed values in this table: only 0 (23,211) and 1 (50,272)** — expected, since every row here was already selected as "recovering" by the same MK/TS logic. Class 0 tracks `niaps=1` closely (21,213 of 21,435 niaps=1 pixels, 99.0%, fall in class 0) but not perfectly — the raster's own exclusion also drops 1,998 additional pixels with `niaps=0` (likely the raster's separate `natural_lc_only` land-cover filter, per its JSON metadata) | 2000-2022 (raster metadata `created: 2026-03-25`) | 100% (raster fully covers SA; sampled at every pixel) |
| `trajectory_class_label` | (derived from json legend) | text label for `trajectory_class` | n/a | see above | n/a | 100% |
| `HCAS_score` | benchmarked_condition.parquet | calibrated Habitat Condition Assessment score vs weighted natural benchmarks (HCAS v3.1, see `BENCHMARKING_STEPS_v2.md`) | ↑ (0.101≈highly modified .. 0.944≈near-reference) | 0-1 (calibrated via PCHIP anchors 0→0.101, 1→0.944) | built from NBR/NDMI/NDWI departure, imagery period not stated in available docs | **0%** — no coverage in AOI (see caveat) |
| `comp_dep` | " | composite standardized departure (Manhattan distance, 3 spectral indices) from weighted natural benchmarks, pre-calibration | ↓ (0=no departure) | standardized units, nominal cutoff ~2.0 | " | **0%** |
| `NBR_diff`, `NDMI_diff`, `NDWI_diff` | reference_departure_with_intervals.parquet | observed-minus-predicted departure for Normalized Burn Ratio / NDMI / NDWI vs the expected-reference-condition model | ↓ (0=matches expected reference) | index units (~-1..1 nominal per-index range, departures typically small fractions) | not stated | **0%** |
| `hcas_join_method` | (derived) | always `"no_data_in_aoi"` — documents that the 0% coverage above is a source-footprint gap, not a join bug | n/a | constant | n/a | 100% |

---

## Which existing metric is conceptually closest to...

**(a) a "degree of recovery" condition score built from embedding kNN
distances to natural vs. transformed references:**
`recovery_score` (and its `composite_gpp`/`composite_svh` components) is the
closest existing analogue. Specifically `c_eco_sim`/`c_eco_pctl` and
`c_local_sim`/`c_local_pctl` are *already* cosine-similarity-in-AlphaEarth-
embedding-space comparisons to natural reference pixels (`c_local` uses a
geographic K=10-nearest-neighbour natural-reference set, i.e. a kNN
construction very close in spirit to what's being asked for) — the main
difference from a from-scratch kNN-distance condition score is that these
use **cosine similarity** rather than a distance metric, are **percentile-
normalised against a natural-only baseline** rather than scaled against both
natural and transformed extremes, and are **not compared to a "transformed"
reference class at all** (only to natural reference). `recovery_score` folds
these embedding-similarity terms together with GPP/SVH percentile terms
(A, B) into one 0-100 number.

**(b) a per-pixel trend/trajectory class from Theil-Sen + Mann-Kendall:**
Three existing things partially cover this, none completely:
1. `gpp_slope`/`svh_slope` in this table — Theil-Sen slopes, but only for
   pixels that already passed the recovering filter (positive & significant
   by construction), so there is no "degrading"/"stable" contrast within
   this baseline table alone.
2. `trajectory_class`/`trajectory_class_label` (from
   `trajectory_classification_30m.tif`) — the fullest existing equivalent: a
   complete 8-class (7 substantive + nodata) MK+TS-based trajectory typology
   over the whole country, GPP and SVH jointly, 2000-2022, sampled here at
   100% coverage.
3. `sen_slope`/`mk_z`/`mk_p_value`/`trajectory_cluster` from
   `trajectory_analysis_results.parquet` — a genuine per-pixel MK+TS trend
   statistic (GPP only, not joint with SVH) plus a cluster label, but only
   usable for 1.6% of this AOI's pixels because the source file is a sparse
   national sample, not a full-coverage product.

---

## Reproduction

```
& "C:\Users\geethen.singh\.pixi\envs\geo\python.exe" condition_sa\compare\build_baseline.py
```
Reads only from `data\*.parquet` / `.tif` (never modified); writes
`condition_sa\compare\baseline_existing.parquet`. Uses DuckDB lat/lon
predicate pushdown throughout so the 3.5 GB `abandoned_ag_gpp_2000_2022_SA
.parquet` file was only queried for the two ad-hoc `pixel_id` collision
checks documented above (each a targeted `WHERE pixel_id = ...` filter, not a
full scan).
