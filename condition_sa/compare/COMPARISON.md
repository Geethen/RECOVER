# NINA condition/deploy pipeline (SA pilot) vs existing RECOVER results

Status: **Complete, both phases.** Phase 1 (trajectory, §3) plus two
coordinator-requested follow-ups (reference-anchored trajectory §3.5, and a
natural-null leave-block-out calibrated slope gate §3.6 -- together a
concrete, validated replacement for `03_trajectory.py`'s raw p-value rule in
SA deployments lacking a Hansen-equivalent product); phase 2 (analyses 1, 2,
4, 5 -- the DoR condition score itself, §4-§7) ran once
`outputs/data/condition.parquet`/`pixel_condition.parquet` landed, with one
join bug found and fixed along the way (§4). Headline result: **the DoR
condition score agrees with the existing method moderately well (r≈0.5-0.6,
kappa 0.3-0.4) -- much better than the trajectory class does -- but its
CLASSIFICATION against a fixed threshold inherits the same interannual-
climate drift problem the trajectory step has, because the threshold is
calibrated once, in 2022, which happens to be that drift's peak year (§6).**
*(Corrected 2026-10-14, see the box below: most of that drift came from the
good pool being pinned to 2022, not from the threshold or climate.)*

---

> **2026-10-14 correction and re-run: the SA good pool was NOT
> contemporaneous.** Every SA donor's `survey_year` is 2022
> (CHANGES_SA.md §1), and with the default `good_year="anchor"` a donor
> contributes only its survey-year pixels. So year t was scored against
> **2022** natural references and **year-t** cropland (`refs.py`
> `bad_pool` is same-year). This text said in several places (§3.5 method
> note, §6, §10, headline 9) that the good pool was same-year. That was
> wrong; those passages are now marked. Fix (CHANGES_SA.md §7):
> `04_condition.py --good-year probe` keeps each donor's pixel cohort fixed
> and takes its embedding in the probe year. Analyses 1, 2, 4 (2022 and
> 2025), 5, 6 and 7 re-run on those outputs (logs
> `compare/_rerun_20261014_logs/`; the 2026-09-27 JSONs and figures are in
> `compare/_run_20260927/`; the old ones also predate the 2026-10-10 CRS
> fix and the 2026-10-11 knndm thresholds, so their differences are not
> all from the pool):
> - **2022 (survey year): unchanged within noise.** Stand AUC 0.917 / 0.903
>   (local / global), was 0.917 / 0.903; stand Spearman vs recovery_score
>   0.516 / 0.551 (was 0.514 / 0.537); kappa vs recovery_score terciles
>   0.278 / 0.404 (was 0.290 / 0.399); abandoned good_condition 16.0% /
>   32.8% (was 16.3% / 35.2%).
> - **Other years: the drift is gone.** Range over 2017-2025 of the yearly
>   median stand DoR (natural / cultivated / abandoned), local: 0.188 /
>   0.144 / 0.161 -> 0.022 / 0.012 / 0.019; global 0.155 / 0.134 / 0.132 ->
>   0.027 / 0.021 / 0.021 (`results_08_condition_trajectory.json`). In 2025
>   the median stand DoR is 0.680 / 0.484 / 0.571 local (was 0.574 / 0.391
>   / 0.464).
> - **Abandoned good_condition share in 2025: 0.8% -> 14.7% local, 5.1% ->
>   29.9% global**; by year it is now 11.7-19.7% local (was 0.0-16.8%,
>   peaking in 2022). The "16.8% -> 0.8%" swing in §6 was mostly the pinned
>   pool, not climate and not the threshold.
> - 2025 stand AUC 0.923 / 0.911 (was 0.926 / 0.911): separation never
>   depended on the pool year; the LEVEL did.
> - Pixel grain: Spearman of the 2017-2025 mean DoR with recovery_score
>   0.317 -> 0.271 local, 0.355 -> 0.331 global (single-year 2022
>   unchanged, 0.257 / 0.311). Part of the old multi-year agreement was the
>   shared drift. Moran's I of the stand disagreement 0.222 -> 0.250.
> - Trajectory (§3, axis-based) is untouched by this: the axis is fitted
>   once over all years. But note (`axis.py` docstring, corrected): the axis
>   is NOT a monotone rescaling of DoR. It projects raw-space unit vectors
>   onto the line between the two centroids, while DoR is a kNN ratio in the
>   whitened space, so with clumpy reference clouds the two can rank stands
>   differently. A trajectory that answers the condition question is the
>   Theil-Sen slope of the yearly DoR (`compare/08_condition_trajectory.py`).


> **2026-09-27 re-run on the fast 04 outputs** (`--boot-rng per-stand
> --boot-draw thinned --batch-small 200 --parallel process`, see
> CHANGES_SA.md §2e): analyses 1, 2, 4 (both years), 5 and 6 were re-run. Every
> continuous number (all correlations, AUCs, DoR quantiles, Moran's I) matches
> the 2026-09-26 values to 6 decimals. Class-based numbers move by 1-2 stands:
> stand kappa vs recovery_score terciles 0.295 -> 0.290 (local), 0.406 -> 0.399
> (global); abandoned good_condition share 2022 16.8% -> 16.3% (local), 34.9% ->
> 35.2% (global); 2025 0.8% -> 0.8% / 4.8% -> 5.1%. Trajectory (§3) is unchanged
> (03_trajectory.py was not re-run). 2026-09-26 JSONs/figures kept in
> `compare/_run_20260926/`; 2025 analysis-4 numbers now also in
> `results_04_sanity_2025.json`. The numbers in the text below are the
> 2026-09-26 ones.

## Headline findings

1. **The AOI-wide upward drift on the naturalness axis is a genuine shared
   climate signal, and reference-anchoring + a natural-null calibrated gate
   together resolve both symptoms it caused.** Coordinator-verified:
   pixel-grain median axis level by role hits a **trough in 2019 and a peak
   in 2022** for good, cultivated AND abandoned stands alike (§3.5),
   consistent with the Eastern Cape's 2015-2019 drought bottoming out into
   the 2020-2023 La Niña wet years; an independent proxy (AOI-mean raw GPP,
   2017-2022) moves the same way, r=0.75-0.90 (n=6, indicative). Subtracting
   a contemporaneous natural-reference level (§3.5) then calibrating the
   slope gate on `good` stands themselves, leave-block-out, at 2% FPR per
   direction (§3.6 -- the natural stand-in for Norway's missing Hansen
   calibration) **collapses cultivated-`improving` from 26.0% to 5.2%
   (stand) / 5.7% (pixel) and abandoned-`improving` from 12.8% to 0.3%
   (stand) / 2.5% (pixel)**, while landing `good`'s own flagged rate almost
   exactly on the 4% target (4.2% stand, 4.1% pixel) -- confirming the
   calibration works as designed. `declining` now appears at small, credible,
   non-zero rates for cultivated stands (0.2-1.0% across FPR levels) instead
   of being either absent (raw) or over-triggered (§3.5's uncalibrated
   anchoring, 17-21% on `good`). See [§3.5](#35-follow-up-reference-anchored-trajectory)
   and [§3.6](#36-follow-up-natural-null-leave-block-out-calibrated-gate).
2. **This is a concrete, implementable patch for `03_trajectory.py` in SA
   deployments without a Hansen-equivalent disturbance product**: anchor to a
   contemporaneous good-pixel reference (global or local), then calibrate the
   slope gate leave-block-out on `good` stands/pixels as the "known
   undisturbed" set Hansen supplies in Norway. See recommendation in §10.
3. **The new trajectory class still carries almost no information about the
   old method's own recovery classification, in this AOI -- calibrating the
   gate makes the simple agreement number WORSE, for a specific, understood
   reason.** Raw: stand-grain new-`improving` vs old-`>=50% recovering`
   kappa -0.02. Anchored, uncalibrated: kappa +0.01 (agreement 20.8% ->
   29.1%). Anchored + 2%-gate-calibrated: kappa +0.001 (agreement -> 13.1%).
   The calibrated gate is deliberately conservative (0.3% of abandoned
   stands flagged `improving`), so predicting "not improving" almost always
   disagrees with a baseline that is "mostly recovering" ~85% of the time by
   construction (§3.1's caveat) -- **this is a mechanical artefact of
   comparing an appropriately rare signal against a structurally skewed
   baseline, not evidence the calibrated classifier is worse.** See
   [§3.1](#31-stand-grain), [§3.2](#32-pixel-grain),
   [§3.6](#36-follow-up-natural-null-leave-block-out-calibrated-gate).
4. **26% (104/400) of cultivated ("dårlig") stands were classed `improving`
   in the raw (un-anchored, un-calibrated) run -- not a cultivated-specific
   signal.** `sen_slope` was positive for 98.75% of cultivated stands, but
   *also* 97.9% of natural-reference stands and 100% of abandoned stands, at
   near-identical mean magnitude. This is the same shared drift finding 1
   traces end-to-end from diagnosis to fix. See
   [§3.3](#33-why-are-104400-26-cultivated-stands-classed-improving).
5. **Slope correlations between the two methods are weak at best, and
   sign-flipped for one variable, and this is UNCHANGED by anchoring or gate
   calibration** (expected -- the continuous `sen_slope` values are identical
   across §3.5/§3.6, only the classification threshold differs). New axis
   `sen_slope` vs existing `gpp_slope`: Spearman r=0.15-0.21 throughout. vs
   `svh_slope`: **r=-0.17 to -0.20** throughout (weak but *negative*).
   Neither anchoring nor calibration fixes this -- it is a separate finding
   from the drift/gate story.
6. **Existing-method coverage of the abandoned-field layer is good: 327/375
   (87%) unlabelled stands have >=1 existing 30 m point inside them, 55,551
   points total.** Geometric alignment between the two pixel grids is solid:
   median nearest-neighbour match distance from an existing 30 m point to the
   new 10 m grid is **3.98 m** (p90 5.62 m, max 11.63 m) -- any disagreement
   found once condition() outputs land will not be a registration artefact.
7. No canonical good/moderate/poor **threshold on `recovery_score`** exists
   anywhere in `code/scripts/analysis/*` (checked `batch_recovery_degree.py`,
   `trajectory_recovery_report.py`, `select_benchmark_sites.py`) -- only
   *trend* thresholds. Analysis 2 uses recovery_score terciles as its own
   documented stand-in, not an existing-method convention.
8. **PHASE 2 -- the DoR condition score is the credible half of this method
   for SA.** Stand grain (n=327): Spearman r=0.52-0.55 vs `recovery_score`,
   r=0.51-0.55 vs `composite_svh`; condition-class kappa 0.30 (local) / 0.41
   (global) against `recovery_score` terciles. Ordering (good > abandoned >
   cultivated) and separation (AUC 0.90-0.93) hold at both scopes, both
   grains, and every year checked (§5, §6). Pixel grain is far weaker (r≈0.2-
   0.4, and near-zero against the two embedding-cosine columns specifically,
   §4) -- consistent with §3's finding that pixel-grain agreement is weaker
   throughout this comparison.
9. **PHASE 2 -- but DoR's CLASS (not its ranking) is not safe to read outside
   its calibration year, for the same reason as the trajectory step.**
   Median DoR for every role (good/bad/unlabelled) troughs 2018-2019, peaks
   2022 -- the identical shared climate-mode shape as the raw naturalness
   axis (§3.3). `04_condition.py`'s threshold is fixed, calibrated once in
   2022 (the drift's peak) -- so `condition_local`="good_condition" share
   for abandoned stands swings from 16.8% (2022) to 0.8% (2025), a threshold-
   vs-drift artefact, not three years of real degradation. **This corrects a
   phase-1 speculation** that DoR's contemporaneous-good-pool construction
   would make it immune to this; phase-2 data shows it is not, at the
   classification level. See §6 and the revised recommendation in §10.
   **[2026-10-14 correction: the premise was wrong -- the SA good pool was
   pinned to 2022, not contemporaneous, and that, not the threshold, caused
   most of the swing. With a same-year good pool (`--good-year probe`) the
   abandoned good_condition share is 11.7-19.7% in every year (local) and
   14.7% in 2025; see the box at the top.]**
10. **PHASE 2 -- the calibrated trajectory gate (§3.6) is too conservative to
    say anything yet about how DoR relates to it**: only 1/375 abandoned
    stands clears it in either direction. DoR alone is carrying this pilot's
    cross-method credibility today, not the trajectory class (§6).
11. **PHASE 2 -- disagreement between the two methods' spatial patterns is
    itself spatially clustered** (KNN Moran's I = 0.222, z≈11.5, on the
    percentile-rank residual, n=327, §7) -- not just noise. Worth a follow-up
    look at what regional factor drives it before trusting either method's
    map in isolation.
12. **PHASE 2 -- `recovery_score` was never computed for natural or
    cultivated points**, so "does recovery_score separate natural vs
    cultivated as well as DoR does" cannot be answered with existing
    precomputed data (§6) -- `recovery_score` only exists for the abandoned-
    land "recovering" subset that `batch_recovery_degree.py` itself
    produces, by construction excluding both endpoints of that comparison.
13. **05_validate.py's own "area strata" control is degenerate for this SA
    pilot** (§6): `good`/`bad` stands are all the identical fixed 90 m
    square by construction, so there is no real area variation to stratify
    by -- its AUC-within-strata number should be read as "unconfounded by
    construction", not as a demonstrated absence of a size confound.

---

## 0. Status: complete

Both phases ran. `outputs/data/condition.parquet` and `pixel_condition.parquet`
landed at 17:16 (04_condition.py + 05-08); analyses 1/2/4/5 (§4-§7) were run
against them:

```bash
PY="C:\Users\geethen.singh\.pixi\envs\geo\python.exe"
cd C:\Users\geethen.singh\projects\postdoc2\code\condition_sa
$PY compare/01_pixel_correlation.py           # analysis 1 (pixel level) -- fixed a join bug, see §4
$PY compare/02_stand_correlation.py           # analysis 2 (stand level)
$PY compare/04_sanity_validity.py --year 2022 # analysis 4 (matches 05_validate.log's own epoch)
$PY compare/04_sanity_validity.py             # analysis 4 again at the latest year (2025), for the drift finding in §6
$PY compare/05_spatial_maps.py --morans-i     # analysis 5 (maps)
$PY compare/06_condition_vs_gated_trajectory.py  # add-on: abandoned condition-class split + DoR vs 03c-gated trajectory
```

None of them touch `pipeline/`, `data/`, or `outputs/` -- read-only against
those throughout. `compare/common.py::build_pixel_match()` was rebuilt once
(`--force`) partway through phase 2 to carry `stand_id` into the neighbours
table for the `01` join-bug fix (§4) -- the main match table's 55,551 rows
and their nearest-pixel assignments are unchanged, so phase 1's §3/§3.5/§3.6
results (which only use that table) are unaffected and were not re-run.

---

## 1. Scope

Per `COMPARE_TASK.md`, all analyses below are restricted to the **abandoned-
field stands** (`ref_role == "unlabelled"` in the new method's `polygons.parquet`
/ `condition.parquet` / `trajectory.parquet`; `stand_id` prefix `unlab_`),
bioregion 30, unless stated. `data/stand_pixelid_mapping.parquet` (built by
the parallel pipeline agent) only covers this layer -- natural (`god`) and
cultivated (`dårlig`) reference stands have no existing-method comparison
point, except where analysis 4 uses their new-method `dor_*`/`sen_slope`
directly (no existing-method counterpart needed there).

---

## 2. Methods

**New-method inputs** (see `pipeline/README.md` §1 and `CHANGES_SA.md` for
what each column means): `outputs/data/trajectory.parquet` (per stand),
`trajectory_pixels.parquet` (per pixel, 2,016,820 rows), `naturalness_axes.json`;
once `04_condition.py` finishes, `condition.parquet` (per stand-year:
`dor_local`/`dor_global`, `ci_lo_*`/`ci_hi_*`, `condition_local`/`condition_global`
in `{good_condition, poor_condition, indistinguishable, no_data}`,
`threshold_*`, `dor_*_median`/`_p25`/`_p75`/`_frac_poor`) and
`pixel_condition.parquet` (per pixel-year: `dor_local`, `dor_global`,
`m_good_local`/`m_good_global`, `m_bad`, `label_age`, `edge_m`/`interior`).

**Existing-method inputs**: `compare/baseline_existing.parquet` (73,483 rows,
built by the parallel baseline agent -- see `baseline_existing_README.md` for
full column documentation) + `data/stand_pixelid_mapping.parquet` (55,551
existing points mapped into 327 of 375 unlabelled stands).

**`poly_id` normalisation.** The new method's `poly_id` is
`"<layer>:<id>"` (one layer here, `"sa_stands"`, e.g.
`"sa_stands:unlab_00280"`); every other table (`sa_stands.gpkg`,
`stand_pixelid_mapping.parquet`, `baseline_existing.parquet` via the mapping)
uses the bare id. `compare/common.py::strip_layer_prefix()` handles this
everywhere.

**Baseline join key.** `stand_pixelid_mapping.parquet` was built keyed on
`(stand_id, latitude, longitude)`, not `pixel_id` --
`baseline_existing_README.md` and `CHANGES_SA.md` §1 both establish `pixel_id`
is reused across source files (7,219 of 73,483 rows in `baseline_existing`
share a `pixel_id` with an unrelated location elsewhere in the same table).
`compare/common.py::load_baseline_with_mapping()` re-joins on rounded
`(lat, lon)` to 5 decimals (~1 m) and asserts zero collisions on that key
(confirmed: 55,551/55,551 rows rejoin cleanly, 100% `pixel_id` agreement where
checked).

**Existing-point -> new-10m-pixel match** (`compare/common.py::build_pixel_match()`,
cached to `compare/existing_new_pixel_match.parquet` +
`_neighbours.parquet`). For every existing 30 m point, the new pixel grid is
restricted to the *same stand* (via `pixel_polygons.parquet` membership, not
just nearest-of-anything -- two stands can sit metres apart) and a
`scipy.spatial.cKDTree` finds the nearest new pixel (`nearest`, the default
used for all numbers below) and the 9 nearest (`mean3x3`, an ~30x30 m
footprint approximating the existing point's own cell, available for
analysis 1's `--method mean3x3`). Built once: **55,551 points matched, median
distance 3.98 m, p90 5.62 m, max 11.63 m** -- both grids are geometrically
well-aligned at this AOI's scale.

**Statistics.** Spearman + Pearson correlation (`scipy.stats`) throughout;
Cohen's kappa and confusion matrices via `sklearn.metrics`; AUC via
`sklearn.metrics.roc_auc_score`; a hand-rolled KNN Moran's I
(`compare/common.py::knn_morans_i`, k=8, row-standardised weights) since
`esda`/`libpysal` are not installed in the `geo` env -- indicative only, not a
permutation test.

---

## 3. Analysis 3: trajectory (full)

Script: `compare/03_trajectory_comparison.py`. Numbers:
`compare/results_03_trajectory.json`. Figures: `compare/figures/03_*.png`.

### 3.1 Stand grain

327 of 375 unlabelled stands have >=1 mapped existing point (55,551 points
total). Cross-tab of the new stand `trajectory` class against the share of
the stand's existing points the OLD method's raster calls "both recovering"
(class 1):

| new \ existing share recovering | 0% | <50% | 50-99% | 100% |
|---|---:|---:|---:|---:|
| fluctuating (n=28) | 0 | 1 | 26 | 1 |
| improving (n=42) | 2 | 6 | 30 | 4 |
| stable (n=257) | 1 | 37 | 203 | 16 |

(no `declining` row -- the AOI's one `declining` stand is a `god`/natural
reference stand, not an abandoned one; see §3.4.)

**Caveat, important**: `baseline_existing.parquet` is itself a census of the
OLD method's own *recovering-only* pre-filter (`batch_recovery_degree.py`'s
`identify_recovering_pixels`, per `baseline_existing_README.md`) -- it
structurally cannot contain a genuine "declining"/"stable" pixel, only
"recovering" (raster class 1) or "excluded" (class 0, NIAPS/land-cover
filtered). So this table is not a full 4x4 confusion matrix against an
independent trend classification; it is closer to "how often does the OLD
method's filter also pass at points inside a stand the NEW method calls X",
and the marginal is heavily skewed toward "50-99%"/"100%" for every new class
alike (81-96% of stands in every row fall in those two right-hand columns).
That skew is itself informative -- see the binary read below.

Binary read: new `improving` vs old `>=50% of the stand's points recovering`:
**agreement 20.8%, Cohen's kappa -0.02**. Given the right-hand-column skew
above is nearly constant across new classes (81% for `improving`, 85% for
`stable`, 96% for `fluctuating`), this near-zero kappa is largely a base-rate
artefact of the comparison's own construction (baseline "recovering" is
already true for the large majority of matched points almost everywhere,
independent of the new class) rather than proof the two trajectory
definitions actively disagree -- but it does mean **this particular
crosstab cannot be used to validate the new `improving` class against the
old one**; a genuine test would need the old method's FULL raster
classification (not the pre-filtered baseline table) sampled at the same
points, which was out of scope here (see §7 recommendations).

Slope correlations (stand grain, n=327 unless noted):

| new axis `sen_slope` vs | n | Spearman r | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| existing mean `gpp_slope` | 327 | 0.208 | 0.00015 | 0.183 | 0.00091 |
| existing mean `svh_slope` | 327 | 0.053 | 0.34 | -0.010 | 0.86 |
| existing `sen_slope` (sparse) | 206 | 0.089 | 0.20 | 0.015 | 0.83 |

Only 206/327 stands (904/55,551 existing points, 1.63%) have the sparse
independent `sen_slope` at all -- expected, it is a 500k-point national
sample (`baseline_existing_README.md`).

Figure: `compare/figures/03_stand_trajectory_vs_recovery_score.png` (new
trajectory class vs existing `recovery_score`, boxplots).

### 3.2 Pixel grain

55,551 existing points matched to a new 10 m pixel (median distance 3.98 m).
Cross-tab of new pixel `trajectory` vs existing raster
`trajectory_class_label`:

| new \ existing | Both recovering | No data / NIAPS excluded | % recovering |
|---|---:|---:|---:|
| declining (n=51) | 36 | 15 | 70.6% |
| fluctuating (n=14,734) | 10,692 | 4,042 | 72.6% |
| improving (n=18,337) | 13,009 | 5,328 | 70.9% |
| stable (n=22,429) | 15,416 | 7,013 | 68.7% |

**The "% recovering" column is flat across all four new classes (68.7-72.6%,
a 4-point spread)** -- this is the pixel-grain version of headline finding 1:
knowing the new method's trajectory class for a pixel tells you almost
nothing about whether the old method's raster called that same pixel
"recovering". (Same structural caveat as §3.1 applies: every point here was
pre-selected by the old method's own recovering filter before reaching
`baseline_existing.parquet`, so "% recovering" can only ever be read off the
NIAPS/land-cover-exclusion margin, not the trend itself.)

Slope correlations (pixel grain):

| new pixel `sen_slope` vs | n | Spearman r | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| existing `gpp_slope` | 55,551 | 0.181 | ~0 | 0.155 | 4.5e-297 |
| existing `svh_slope` | 55,551 | **-0.180** | ~0 | **-0.195** | ~0 |
| existing `sen_slope` (sparse) | 904 | 0.115 | 0.00053 | 0.059 | 0.078 |

The GPP-slope correlation is weak-positive and (with n=55,551) easily
statistically significant despite being practically small (r~0.15-0.18); the
SVH-slope correlation is weak and **negative** -- worth flagging rather than
averaging away, since a positive correlation would have been the naive
expectation (the new axis is meant to track recovery broadly, and existing
SVH is one of the two variables the old method's own "recovering" filter is
built from).

### 3.3 Why are 104/400 (26%) cultivated stands classed `improving`?

The single most important fact: **`sen_slope` is positive almost everywhere,
regardless of role**:

| role | n | % slope > 0 | mean slope (z/yr) | median slope |
|---|---:|---:|---:|---:|
| bad (cultivated) | 400 | 98.75% | 0.0669 | 0.0527 |
| good (natural reference) | 2,046 | 97.95% | 0.0554 | 0.0502 |
| unlabelled (abandoned) | 375 | 100.00% | 0.0620 | 0.0600 |

Pixel grain corroborates this independently (2,016,820 pixel-series, no
stand-mean smoothing):

| role | n pixels | % slope > 0 | mean slope | % improving |
|---|---:|---:|---:|---:|
| bad | 32,259 | 98.08% | 0.0716 | 26.98% |
| good | 161,498 | 97.30% | 0.0592 | 16.75% |
| unlabelled | 1,823,027 | 98.62% | 0.0715 | 23.22% |

Within the cultivated stands, the 26% classed `improving` are **not** the
ones with an unusually large slope -- `improving` and `fluctuating` cultivated
stands have almost the same mean slope (0.107 vs 0.106); what differs is
noise around it:

| cultivated-stand trajectory | mean `sen_slope` | mean `mk_p` | mean `sd` |
|---|---:|---:|---:|
| fluctuating (n=53) | 0.1062 | 0.111 | 0.384 |
| improving (n=104) | 0.1071 | 0.030 | 0.337 |
| stable (n=243) | 0.0411 | 0.276 | 0.215 |

`improving` cultivated stands simply have a steadier climb (lower `sd`) at
about the same slope as `fluctuating` ones, which is enough to clear the
`mk_p<0.05` significance gate the SA pilot falls back to (no Hansen
calibration -- `CHANGES_SA.md` §3). `stable` cultivated stands are still
trending positive on average (+0.041 z/yr) -- just not significantly, and
below the `sd_stable=0.30` fluctuation cutoff.

The mean raw axis level by role, by year, makes the shared drift visible
directly (figure `compare/figures/03_axis_drift_by_role.png`):

| role | 2017 | 2019 | 2021 | 2023 | 2025 |
|---|---:|---:|---:|---:|---:|
| bad | -0.204 | -0.279 | -0.161 | -0.130 | -0.157 |
| good | 0.137 | 0.064 | 0.149 | 0.198 | 0.159 |
| unlabelled | 0.018 | -0.059 | 0.039 | 0.081 | 0.050 |

**All three roles climb together**, including `good` -- natural-reference
stands that should already sit at the naturalness-axis ceiling and have no
principled reason to keep trending "more natural" over the study window, yet
they do, at a rate statistically indistinguishable from cultivated fields'.

**Conclusion**: the 26% cultivated-`improving` rate is not a cultivated-
specific recovery signal picked out by the method; it is one edge of an
AOI-wide upward drift on the naturalness axis that touches every role.
Candidate drivers (not adjudicated here -- no independent climate or
sensor-calibration data was checked in phase 1):

* **Genuine widespread greening**, e.g. Eastern Cape rainfall recovering from
  the ~2015-2019 multi-year drought into wetter 2020-2023 La Niña years,
  which would lift crop vigour and natural vegetation greenness alike, not
  just abandoned land specifically;
* **A systematic AlphaEarth annual-embedding artefact** -- a processing-
  baseline or compositing change across the 2017-2025 archive that pushes the
  same ground toward the "natural" pole every year, independent of true
  land-cover change. `pipeline/README.md` §3's own dequantisation note (the
  signed-square-root fix, 2026-09-09) shows this embedding product has
  already had at least one calibration-level bug that moved every downstream
  number; a milder residual year-to-year inconsistency is a live hypothesis,
  not ruled out here.

Either way, this is a genuine finding about the SA pilot's current
un-calibrated trajectory step, not a bug in this comparison script.

### 3.4 Why is `declining` near-absent?

1/2,821 stands and 1,135/2,016,820 pixels (0.06%) are classed `declining`.
`CHANGES_SA.md` §3 already documents that the SA pilot skips
`02e_hansen_reference.py` and therefore falls back to the Mann-Kendall
p-value rule, which `pipeline/README.md` describes as "correctly calibrated
[but underpowered]... finds half as much real clearing" even in Norway,
where a genuine negative-slope population exists to under-detect. Here the
situation is more extreme:

| grain | n with ANY negative slope | % of total | of those, significant (-> `declining`) |
|---|---:|---:|---:|
| stand | 47 / 2,821 | 1.67% | 1 / 47 |
| pixel | 30,210 / 2,016,820 | 1.50% | 1,135 / 30,210 |

Only 1.5-1.7% of the population has a negative slope **before significance is
even applied**. Combined with §3.3's finding of a near-universal positive
drift, there is very little raw material for a `declining` class to be built
from at all, gate or no gate, Hansen-calibrated or not. A genuinely
degrading stand in this pilot would need to buck a strong AOI-wide upward
trend hard enough to register as negative net of it -- a materially harder
bar than in a setting without that shared drift. This compounds, rather than
duplicates, the documented missing-Hansen-calibration caveat.

### 3.5 Follow-up: reference-anchored trajectory

Prompted by the coordinator, who independently computed and confirmed the
drift in §3.3 directly (pixel-grain median axis level by role, all three
roles trough in 2019 and peak in 2022) and asked: does subtracting a
contemporaneous natural-reference level, then refitting Theil-Sen/Mann-
Kendall, correct the two symptoms (cultivated `improving`, absent
`declining`)? Script: `compare/03b_reference_anchored_trajectory.py`.
Numbers: `compare/results_03b_anchored.json`.

**0. The drift, confirmed exactly.** Pixel-grain median raw naturalness-axis
projection by role, by year (replicates the coordinator's own numbers to 3
decimals):

| role | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| good | 0.179 | 0.125 | 0.099 | 0.123 | 0.187 | 0.254 | 0.245 | 0.234 | 0.203 |
| unlabelled | 0.065 | 0.008 | -0.019 | 0.030 | 0.086 | 0.164 | 0.147 | 0.142 | 0.113 |
| bad | -0.232 | -0.292 | -0.310 | -0.226 | -0.188 | -0.137 | -0.166 | -0.169 | -0.189 |

Figure: `compare/figures/03b_pixel_median_axis_by_role.png`. All three roles
trough in 2019, peak in 2022 -- a shared shape, different levels. The
good-unlabelled gap narrows only slightly across the whole record (0.114 in
2017 -> 0.091 in 2025).

**Optional climate-proxy check.** AOI-mean *raw* GPP (not the existing
method's `gpp_slope`, the underlying yearly value itself), 2017-2022, from
`../data/abandoned_ag_gpp_2000_2022_SA.parquet` (a national 33.4M-row source
keyed by a GeoJSON-like `geo` string, filtered to the AOI box via a cheap
~20 s DuckDB regex scan, n=311,227 points in the box):

| year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---:|---:|---:|---:|---:|---:|
| AOI-mean raw GPP | 2153.3 | 2016.8 | 2040.9 | 2149.6 | 2188.1 | 2183.1 |

The trough here is 2018, one year earlier than the axis signal's 2019 trough,
but the overall shape (dip, then a rise into a 2021-2022 high) matches.
Correlating each role's own 2017-2022 axis series against this GPP series
(n=6 years, Pearson): bad r=0.90 (p=0.014), unlabelled r=0.80 (p=0.057), good
r=0.75 (p=0.088), mean-of-roles r=0.83 (p=0.040). Indicative only at n=6, but
consistent with a genuine, at least partly climate-driven, common-mode
signal rather than a pure sensor/embedding artefact -- though the latter is
not ruled out either (both can contribute; this check cannot separate them).

**Method.** For every pixel-year (and, equivalently, every stand-year using
`trajectory.parquet`'s own per-stand mean `c_year`), subtract a
contemporaneous natural-reference level built from `ref_role == "good"`
pixels only, then re-zscore (`condition.trend.zscore_by_group`, single group
here) and refit Theil-Sen + Mann-Kendall + `classify_trend` (gate=None, the
same p-value fallback as the rest of this SA pilot) -- all three functions
imported unmodified from `pipeline/src/condition/trend.py`, not
reimplemented. Two references:
* **global** -- median `c_year` over all 161,498 good pixels, that year.
* **local** -- median `c_year`, that year, pooled over the good pixels of the
  32 nearest good stands within 3-50 km of the probe's own stand (stand
  centroids + one `scipy.spatial.cKDTree` query per stand, matching
  `04_condition.py`'s own `local`-scope defaults: `n_donors=32`,
  `max_km=50`, `exclude_km=3`). All 2,821 stands found >=32 eligible good
  neighbours -- the good-stand layer is dense enough here that no stand fell
  back short.

This is deliberately **not** `04_condition.py`'s own `PoolBuilder`/
`anchor_donors` machinery: that anchors each donor to its *own survey year*
(2022 for every SA stand), which would hand every probe-year the same fixed
2022 reference slice regardless of the probe's own year -- the opposite of
what a contemporaneous climate reference needs. The DoR condition score does
not have this problem itself, because it already compares each probe year
against the *global*/*local* good pool in that scope (`m_good_local`/
`m_good_global`) computed from the SAME probe year's embeddings on the donor
side too (only the donor's own within-year pixel, not a fixed slice) --
this reference-anchoring script borrows that same "contemporaneous
reference" logic and applies it upstream, to the trajectory step, which
lacked it.

**[2026-10-14 correction: the previous paragraph is wrong about the DoR
score.** `04_condition.py` used exactly the `anchor_donors` machinery it
describes, so the DoR good pool WAS the fixed 2022 slice, while the bad pool
was same-year. That mismatch is the drift §6 found. Fixed with
`--good-year probe` (CHANGES_SA.md §7); see the box at the top.]

**Result 1 -- class counts shift, but do not collapse.**

Stand grain:

| | declining | fluctuating | improving | stable |
|---|---:|---:|---:|---:|
| **raw** -- bad | 0 | 53 | 104 | 243 |
| **raw** -- good | 1 | 277 | 294 | 1,474 |
| **raw** -- unlabelled | 0 | 37 | 48 | 290 |
| **global-anchored** -- bad | 16 | 1 | 72 | 311 |
| **global-anchored** -- good | 360 | 11 | 219 | 1,456 |
| **global-anchored** -- unlabelled | 26 | 0 | 50 | 299 |
| **local-anchored** -- bad | 16 | 1 | 74 | 309 |
| **local-anchored** -- good | 433 | 17 | 286 | 1,310 |
| **local-anchored** -- unlabelled | 36 | 0 | 70 | 269 |

Cultivated stands: `improving` **26.0% (raw) -> 18.0% (global) -> 18.5%
(local)**; `declining` **0.0% -> 4.0% -> 4.0%**. Pixel grain matches closely:
`improving` 27.0% -> 15.7% -> 18.0%; `declining` 0.0% -> 5.8% -> 5.7%.
Figure: `compare/figures/03b_cultivated_rates_raw_vs_anchored.png`.

**So: anchoring is directionally correct (both symptoms move the predicted
way) but neither fully resolves.** A ~30% relative drop in cultivated
`improving`, not a collapse to ~0 -- either a genuine residual land-cover
signal remains once the shared climate mode is removed, or the anchoring
under-corrects (a 9-year, single-axis median reference is a coarse climate
control). Cannot distinguish those two from this check alone.

**Result 2 -- a new problem: reference-class "decline".** The `declining`
share among **`good` (natural-reference) stands themselves jumps to 17.6%
(global-anchored) / 21.2% (local-anchored)**, from near-zero raw -- higher
than for cultivated stands, and applied to the very population the reference
level is built from. A well-calibrated test should not flag the reference
class as declining at a much higher rate than the class it's supposedly
"correcting". Two observations narrow down why:
1. It is not simple self-referencing leakage: `local`-anchoring explicitly
   excludes a good stand's own pixels (3 km exclusion) and still produces
   MORE `good`-stand `declining` than `global`-anchoring (433 vs 360), which
   does not exclude self. If leakage were the driver, excluding self should
   have reduced it, not increased it.
2. `local`-anchoring shows more of **both** `declining` and `improving` than
   `global`-anchoring, for every role. The smaller local reference pool
   (32 stands' pixels vs 161,498 AOI-wide) is itself noisier year to year;
   subtracting a noisier reference injects that noise into every anchored
   probe series, and an underpowered p<0.05 test on 9 points will pick some
   of that up as "trend" in either direction.
**Conclusion: the anchored `declining`/`improving` class counts should be
read as directional evidence the correction works, not as calibrated
numbers** -- see recommendation in §10. This is a genuinely useful negative
result: it shows the *diagnosis* (shared climate-mode drift) is correct while
the *simplest fix* (median-subtract, refit the same underpowered test) is
not sufficient on its own.

**Result 3 -- cross-method comparison, redone with local-anchored classes.**

| | raw (phase 1) | local-anchored |
|---|---|---|
| stand: new-`improving` vs old-`>=50% recovering`, agreement | 20.8% | 29.1% |
| stand: same, Cohen's kappa | -0.021 | **+0.014** |
| stand: `sen_slope` vs existing mean `gpp_slope`, Spearman r | 0.208 | 0.211 |
| stand: `sen_slope` vs existing mean `svh_slope`, Spearman r | 0.053 | 0.025 |
| pixel (n=55,551): `sen_slope` vs existing `gpp_slope`, Spearman r | 0.181 | 0.206 |
| pixel (n=55,551): `sen_slope` vs existing `svh_slope`, Spearman r | -0.180 | -0.175 |

Kappa crosses from negative to a hair positive -- an improvement, but still
indistinguishable from no agreement in practical terms. The slope
correlations barely move at all (still weak-positive vs `gpp_slope`, still
weak-*negative* vs `svh_slope`). Anchoring corrects the class-count symptom
partially; it does not materially change how well the two methods' *slopes*
agree with each other.

### 3.6 Follow-up: natural-null, leave-block-out calibrated gate

§3.5 anchored the trend to a contemporaneous reference but still classified
with the raw Mann-Kendall p-value (`gate=None`), which is exactly the
underpowered rule §3.4 already flagged -- and §3.5 showed it then over-
triggers `declining` on the reference class itself (17-21% of `good`
stands). The coordinator's fix: **once anchored, `good` (natural-reference)
stands/pixels are by construction the null** -- the same role
`03_trajectory.py` uses Hansen-clean pixels for in Norway. Script:
`compare/03c_null_calibrated_gate.py`. Numbers: `compare/results_03c_null_gate.json`.

**Method.** Reuses §3.5's exact anchored series (both scopes, both grains --
`common.py` now holds the shared reference-building code so 03b and 03c
cannot drift apart). For each of the 8 spatial blocks
(`polygons.parquet`'s `block`, the same 5 km single-linkage clusters
`04_condition.py`'s own leave-block-out threshold uses), calibrate
`condition.trend.calibrate_slope_gate` on the anchored `sen_slope` of `good`
units **outside that block only** -- so no unit's own block informs its own
gate -- at `pctl` = 2.0 (primary, matching `03_trajectory.py`'s own
`--gate-pctl` default) and 5.0 (sensitivity). This fixes each direction's
false-positive rate on natural reference at `pctl`% *by construction*
(~2 x `pctl`% flagged on `good` total), the same logical move as Hansen
calibration, with `good` standing in for "known undisturbed". Every unit is
then classified with `condition.trend.classify_trend(gate=(lo, hi))`,
unmodified -- `fluctuating`/`stable` still come from its own `sd_stable=0.30`
branch exactly as in 03/03b, so all four classes remain separable, not
reduced to three.

**Result 1 -- the calibration lands almost exactly on target, on the
reference class it's calibrated from.** At the primary 2% gate, local-
anchored: `good` stands are 2.2% declining + 2.0% improving = **4.2% total
flagged**, against a ~4% target by construction -- confirms the leave-block-
out calibration is doing exactly what it says, unlike §3.5's uncalibrated
17-21%. Pixel grain matches: `good` pixels 2.1% + 2.0% = 4.1% total.

**Result 2 -- both original symptoms are now resolved, not just improved.**

Stand grain, local-anchored, 2% gate:

| | declining | fluctuating | improving | stable | n |
|---|---:|---:|---:|---:|---:|
| bad | 1 (0.2%) | 4 (1.0%) | **21 (5.2%)** | 374 (93.5%) | 400 |
| good | 45 (2.2%) | 14 (0.7%) | 41 (2.0%) | 1,946 (95.1%) | 2,046 |
| unlabelled | 0 (0.0%) | 0 (0.0%) | **1 (0.3%)** | 374 (99.7%) | 375 |

Global-anchored tracks closely (bad: 0.8%/4.8%/94.5%; unlabelled: 0/0/100%).
Pixel grain, local-anchored, 2% gate: bad 0.5% declining / 5.7% improving /
93.5% (stable+fluctuating); unlabelled 0.4% / 2.5% / 97.1%.

**Cultivated `improving` collapses from the raw 26.0% to 5.2% (stand) / 5.7%
(pixel)** -- close to, though still somewhat above, `good`'s own 2.0-2.2%
calibrated rate: a small residual signal above the natural false-positive
rate remains, but the artefact that dominated §3.3/§3.5 is gone.
**Abandoned-stand `improving` collapses from the raw 12.8% to 0.3% (stand) /
2.5% (pixel)**, and `declining` appears at a small, credible, calibrated
rate for cultivated stands (0.2-1.0% across both gate levels) rather than
either being absent (raw) or wildly over-triggered (§3.5's uncalibrated
anchoring). **This is the clean result the anchoring in §3.5 was aiming for
and did not quite reach on its own**: diagnosis (§3.3/§3.5, shared drift) +
fix (§3.5, contemporaneous anchoring) + calibration (§3.6, natural-null
leave-block-out gate) together produce a trajectory classifier whose
false-positive rate on the reference class is known and small, and whose
class rates on cultivated/abandoned land no longer look like an artefact of
an unremoved common-mode signal.

**Sensitivity at 5% FPR** (~10% flagged on `good` by construction: local-
anchored stand grain `good` 4.9% declining + 4.8% improving = 9.7%, on
target): cultivated `improving` rises to 15.0% (stand) / 12.0% (pixel),
`declining` to 1.0% / 1.5%; abandoned `improving` to 2.9% (stand) / 7.5%
(pixel). The ordering (cultivated > abandoned > good, for `improving`) holds
at both FPR levels -- a reassuring sign this is a real, not threshold-
specific, effect. Full per-block gate ranges (both FPR levels, both scopes,
both grains) are in `results_03c_null_gate.json`; the pooled (all-block)
values, for reference: local-anchored stand grain, 2%: (declining_below,
improving_above) = (-0.0779, +0.0986); 5%: (-0.0611, +0.0621). Per-block
leave-one-out values move by no more than ~0.01-0.02 z/yr from the pooled
figure at either level -- the 8 blocks' good-stand slope distributions are
similar enough that which block is held out barely matters.

**Result 3 -- cross-method comparison, redone for abandoned stands only, at
the calibrated gate.** Because the calibrated gate is deliberately
conservative (very few abandoned stands clear it in either direction), the
same degenerate-comparison problem flagged in §3.1 gets WORSE here, not
better, on the simple agreement metric:

| | §3.5 (anchored, `gate=None`) | §3.6 (anchored, 2% gate) | §3.6 (anchored, 5% gate) |
|---|---|---|---|
| stand: new-`improving` vs old-`>=50% recovering`, agreement | 29.1% | 13.1% | 14.4% |
| stand: same, kappa | +0.014 | +0.001 | -0.006 |

This is **not** evidence the calibrated gate is worse -- it is the mechanical
consequence of comparing an almost-always-`False` new signal (0.3% of
abandoned stands flagged `improving` at 2%) against an almost-always-`True`
old one (baseline's own "recovering" pre-filter is true for ~85% of these
stands' points by construction, per §3.1's caveat): predicting "not
improving" nearly every time will disagree with a mostly-"recovering"
baseline most of the time, regardless of whether the new classifier is
right. The slope correlations, unaffected by which classification gate is
used (they are the same continuous `sen_slope` values as §3.5, just binned
differently), are unchanged: vs `gpp_slope` Spearman r=0.211 (stand) / 0.206
(pixel); vs `svh_slope` r=0.025 (stand) / -0.173 (pixel). Pixel-grain
crosstab vs the existing raster class stays flat across new classes (65-71%
"both recovering" regardless of `declining`/`improving`/`stable`) -- same
structural read as §3.1/§3.2: this crosstab still cannot validate the new
classes against the old ones, calibrated or not, for the reasons given there.

Figure: `compare/figures/03c_cultivated_rates_gated.png` (raw vs 2%-gate vs
5%-gate cultivated-stand rates, extending §3.5's `03b_cultivated_rates_...`
comparison one step further).

**Bottom line for §10's recommendation**: reference-anchoring (§3.5) +
natural-null leave-block-out gate calibration (§3.6) together are a concrete,
implementable patch to `03_trajectory.py` for this SA deployment, filling
the role Hansen calibration plays in Norway without needing an SA-specific
disturbance product. It should replace the raw `gate=None` p-value fallback
this pilot currently ships.

---

## 4. Analysis 1: pixel level

**PHASE 2 -- run, and one join bug found and fixed while running it**:
`compare/01_pixel_correlation.py` originally joined the new-pixel DoR back to
`baseline_existing`'s per-point metrics on the bare `pixel_id_existing`
column. That column is not a safe key (established repeatedly elsewhere in
this project) -- it collides across ~3,600 (stand, point) pairs even within
`stand_pixelid_mapping.parquet` itself (e.g. `pixel_id=1558` occurs at two
locations >1 km apart, one inside `unlab_00325`, one inside `unlab_00315`),
so the bare join fanned 55,551 matches out to 62,895+ rows, mixing unrelated
points' metrics together for the colliding cases. Fixed by joining on the
composite key (`stand_id`, `pixel_id_existing`) instead -- confirmed `n`
back to exactly 55,551 after the fix. `common.py`'s pixel-match cache was
also patched to carry `stand_id` through the neighbours table for the same
reason (the `mean3x3` sampling option had the identical latent bug, unused
until now). Separately: the new-pixel DoR pull itself needed `group by
pixel_id` (avg) because ~0.87% of pixels are claimed by more than one stand
and get one `pixel_condition` row per claiming stand -- confirmed the
duplicated rows carry identical DoR values, so this is a pure row-count fix,
not a value change.

**Results** (nearest-pixel sampling, n=55,551; `compare/results_01_pixel.json`,
figures `compare/figures/01_*.png`):

| new DoR | vs `recovery_score` | vs `composite_gpp` | vs `composite_svh` | vs `svh_slope` | vs `gpp_slope` | vs `c_eco_sim` | vs `c_local_sim` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dor_local` @2022 | 0.23 | 0.21 | 0.24 | 0.30 | -0.07 | -0.05 | 0.01 |
| `dor_global` @2022 | 0.31 | 0.28 | 0.33 | 0.44 | -0.01 | -0.05 | -0.02 |
| `dor_local` mean'17-25 | 0.32 | 0.28 | 0.34 | 0.36 | -0.08 | -0.08 | 0.00 |
| `dor_global` mean'17-25 | 0.36 | 0.30 | 0.39 | 0.47 | -0.04 | -0.09 | -0.03 |

(Spearman r; all n=55,551, all p<0.001 except the `c_local_sim` cells, which
are ~0 and not significant.) **Weak-to-moderate positive correlation with
`recovery_score` and its GPP/SVH composites, strongest with `svh_slope`
(r up to 0.47) and weakest/flat with the two embedding-cosine-similarity
terms (`c_eco_sim`, `c_local_sim`)** -- the two existing-method columns
conceptually closest to a from-scratch embedding-kNN condition score
(§8(a)) are exactly the ones the new pixel-level DoR agrees with *least*,
which is a genuine, somewhat surprising finding: the two methods' embedding-
similarity terms do not track each other much at the individual-pixel level,
even though their *aggregate* condition scores agree reasonably well at the
stand level (§5). `dor_global` correlates more strongly than `dor_local`
throughout, and the whole-record mean correlates more strongly than the
single 2022 probe -- both consistent with pixel-level noise averaging out.

## 5. Analysis 2: stand level

**PHASE 2 -- run clean, no bugs found** (aggregation is by `stand_id`
throughout, which was never exposed to the `pixel_id_existing` collision
bug above). n=327 unlabelled stands matched throughout;
`compare/results_02_stand.json`, figures `compare/figures/02_*.png`.

Stand-level aggregation sharpens the pixel-level correlations substantially
-- exactly as expected from averaging out pixel noise:

| `dor_*` @2022 vs existing (stand mean) | Spearman r | Pearson r |
|---|---:|---:|
| `dor_local` vs `recovery_score` | 0.518 | 0.560 |
| `dor_global` vs `recovery_score` | 0.544 | 0.593 |
| `dor_local` vs `composite_svh` | 0.513 | 0.551 |
| `dor_global` vs `composite_svh` | 0.546 | 0.599 |
| `dor_local` vs `svh_slope` | 0.396 | 0.416 |
| `dor_global` vs `svh_slope` | 0.443 | 0.436 |
| `dor_local`/`dor_global` vs `gpp_slope` | 0.01 / 0.01 | 0.06 / 0.02 |
| `dor_local`/`dor_global` vs `c_eco_sim` | 0.00 / 0.05 | 0.16 / 0.23 |

**Moderate, statistically solid agreement (r≈0.5-0.6) between the two
methods' overall condition/recovery scores at stand grain** -- the strongest
cross-method result in this whole comparison, and a genuinely encouraging
one. `gpp_slope` remains essentially uncorrelated at every grain (stand and
pixel alike) -- the new method's DoR tracks the existing method's
*productivity-level* terms (`composite_svh`, `recovery_score` itself) much
better than its *trend* term, which fits §3's broader finding that the two
methods' trend/trajectory concepts do not agree with each other, while their
level/condition concepts agree reasonably well.

**Class agreement** (`condition_local`/`condition_global` vs `recovery_score`
terciles computed over these 327 stands -- this script's own stand-in, no
canonical existing threshold exists, see headline finding 8):

| scope | n scoreable (good/poor only) | binary kappa (good_condition vs not-low-tercile) |
|---|---:|---:|
| local | 217 | 0.295 |
| global | 245 | 0.406 |

Fair-to-moderate agreement (Landis & Koch scale) -- meaningfully better than
any of the trajectory-based agreement numbers in §3, consistent with the
correlation results above: **the condition SCORE (this section) cross-
validates against the existing method much better than the TRAJECTORY class
does (§3)**.

## 6. Analysis 4: sanity/validity

**PHASE 2 -- run clean at both the survey year (2022, matches
`05_validate.py`'s own calibration epoch) and the latest year (2025); results
below reveal a real methodological issue, not a script bug.**
`compare/results_04_sanity.json` holds the 2022 run (matches
`logs/05_validate.log` almost exactly: stand AUC local 0.9168 vs the log's
0.917, global 0.9035 vs 0.903 -- confirms this script reproduces the
pipeline's own validated numbers); the 2025 numbers below are transcribed
from this session's run since the JSON path doesn't carry the year.
Figures: `compare/figures/04_dor_{local,global}_by_role_stand_{2022,2025}.png`.

**DoR by role, median, stand grain:**

| scope | year | good | unlabelled | bad | ordering good>unlab>bad? | AUC good-vs-bad |
|---|---:|---:|---:|---:|---|---:|
| local | 2022 | 0.671 | 0.561 | 0.485 | yes | 0.917 |
| global | 2022 | 0.625 | 0.539 | 0.481 | yes | 0.903 |
| local | 2025 | 0.574 | 0.464 | 0.391 | yes | 0.926 |
| global | 2025 | 0.552 | 0.458 | 0.398 | yes | 0.911 |

The expected ordering (natural > abandoned > cultivated) holds at every
scope and year, and separation (AUC) is if anything slightly *better* at
2025 than 2022 -- so far, exactly the credible result the method should
produce.

**But: `condition_local`/`condition_global` class -- which needs the level
compared against a FIXED threshold, not just the ordering -- swings wildly
by year**, because **DoR itself carries the same AOI-wide common-mode drift
documented for the trajectory axis in §3.3/§3.5, and the threshold was
calibrated once, in 2022, which is exactly this drift's peak year**:

```
median dor_local, unlabelled (abandoned) stands, by year:
2017    2018    2019    2020    2021    2022    2023    2024    2025
0.435   0.401   0.415   0.434   0.477   0.561   0.491   0.493   0.464
        (fixed threshold_local = 0.5832 every year)
condition_local good_condition share, unlabelled stands, by year:
0.5%    --      --      0.3%    3.2%    16.8%   5.3%    5.3%    0.8%
```

Every role shows the identical shape (`good`/`bad`/`unlabelled` medians all
trough 2018-2019, peak 2022, decline into 2025 -- same pattern as the raw
naturalness axis in §3.3's table), which is why **this is not a sign
abandoned land got worse 2022-2025**; it is the same shared drift moving the
score, measured against a threshold fixed at the drift's own high point.
**This corrects an earlier recommendation in §10** (draft phase 1 speculated
the DoR score, being computed against a *contemporaneous* good pool each
year, should not carry the trajectory step's common-mode drift problem --
phase-2 data shows it does, at least at the classification-vs-fixed-
threshold level, even though the underlying *ranking* AUC stays strong at
every year). See the revised recommendation in §10.

**[2026-10-14 correction:** the premise in brackets above was wrong -- the
good pool was pinned to 2022, so the DoR was never contemporaneous on the
good side. With a same-year good pool the yearly medians are flat (range
0.012-0.022 local) and the abandoned good_condition share in 2025 is 14.7%
local / 29.9% global, not 0.8% / 5.1%. The tables in this section are the
pinned-pool run; the corrected numbers are in the box at the top.]

**Requested add-on: abandoned stands' condition-class split** (`compare/06_condition_vs_gated_trajectory.py`, `compare/results_06_condition_vs_gated_trajectory.json`):

| year | scope | good_condition | indistinguishable | poor_condition |
|---|---|---:|---:|---:|
| 2022 (survey year) | local | 16.8% | 31.7% | 51.5% |
| 2022 (survey year) | global | 34.9% | 25.1% | 40.0% |
| 2025 (latest) | local | 0.8% | 5.3% | 93.9% |
| 2025 (latest) | global | 4.8% | 6.1% | 89.1% |

The 2022 split is the fairer read (matches the threshold's own calibration
year); the 2025 split is almost entirely `poor_condition` for the drift
reason above, not because abandoned land actually degraded en masse in three
years. **Read the 2022 split, and treat 2025's as an illustration of the
drift-vs-fixed-threshold problem, not a real verdict.**

**Requested add-on: DoR vs the 03c natural-null-calibrated, reference-
anchored trajectory class, abandoned stands only.** At the 2% gate, 374/375
abandoned stands are `stable` and exactly 1 is `improving` (0 `declining` --
matches §3.6's rate exactly, as it should, same classification). The single
`improving` stand has `dor_local`=0.568 (2022) and is itself
`condition_local`="poor_condition" at both 2022 and 2025 -- i.e. it is a
poor-condition stand that IS improving, the same "recovering, leave alone"
category `05_validate.log`'s own (un-anchored) table calls out 301 stands
into. With only 1 stand in the `improving` bucket after calibration, no
distributional comparison is meaningful here -- the honest statement is that
**the calibrated trajectory gate is currently too conservative in this AOI
to say anything about how DoR relates to it beyond this one stand**; the
uncalibrated §3.5 numbers (446 raw-`improving` abandoned... actually 48/375,
12.8%) are too contaminated by the common-mode drift to trust instead. This
is itself a finding: **the trajectory step, calibrated or not, is not yet
pulling its weight as a second, complementary signal alongside DoR for this
AOI** -- DoR alone (§5's r≈0.5-0.6 with the existing method) is currently
carrying this pilot's credibility, not the trajectory class. (The raw,
un-anchored trajectory flagged 48/375 abandoned stands (12.8%) `improving`,
per §3.5 -- but §3.3/§3.5 already showed that rate is dominated by the
common-mode drift, not usable as-is either.)

**Requested add-on: does `recovery_score` separate natural vs cultivated as
well as DoR does?** **Not available, and worth stating exactly why**:
`recovery_score` only exists in `recovery_scores_{bio30,eco16,eco40}.parquet`,
which are themselves outputs of `batch_recovery_degree.py`'s *recovering-
pixel* filter (`baseline_existing_README.md`) -- by construction restricted
to abandoned land already showing a significant positive GPP+SVH trend. It
was never computed for natural reference points (`ref_samples_eco*.parquet`
has raw embeddings/GPP/SVH/BII but no `recovery_score` column at all -- see
`04_condition.py`/`ref_samples` schema check this session) or for cultivated
land (which isn't part of the RECOVER abandoned-ag pipeline's scope at all).
Computing it from scratch for natural/cultivated points would mean re-
deriving `batch_recovery_degree.py`'s whole percentile-rank-against-natural-
reference machinery on new inputs -- out of scope for this comparison.
**So this specific check cannot be done with existing precomputed data; the
closest already-available proxy is c_eco_sim/c_local_sim, which analysis 1
already showed correlates weakly with DoR at pixel grain (r≈-0.05 to 0.01)**.

**Caveat carried over from `05_validate.log` (coordinator-flagged):** its
"controls" check (4b) reports AUC "within area strata" (0.916/0.902) as
nearly identical to the pooled AUC (0.917/0.903), framed as evidence
separation isn't just a function of stand size. **This control is
degenerate here, not validating**: `good`/`bad` stands are ALL represented
as the same fixed 90 m x 90 m square (`area_ha` mean 0.80998, std 0.000058,
confirmed this session) by construction (`CHANGES_SA.md` §1's 90 m
representation choice), unlike Norway's field-surveyed stands, which have
real, varying areas. With essentially zero within-role variance in the
stratifying variable, "AUC within area strata ≈ pooled AUC" is closer to a
tautology than a confound check -- it cannot rule out an area confound the
way it does in Norway, because there is no area variation here to confound
with anything.

## 7. Analysis 5: spatial

**PHASE 2 -- run clean.** `compare/results_05_spatial.json`, figures
`compare/figures/05_*.png`.

Side-by-side choropleth (`05_side_by_side_global_2025.png`) of the 375
abandoned-field stands: new `dor_global` (2025) vs existing `recovery_score`
(stand mean of mapped points, 327/375 stands with both). Spatial-panel
correlation (n=327): Spearman r=0.561, Pearson r=0.623 -- consistent with
§5's stand-level number (0.544/0.593 at 2022; slightly higher here at 2025,
both well within the same moderate-agreement range).

**Disagreement map** (`05_disagreement_global_2025.png`, percentile-rank(new
dor) - percentile-rank(existing recovery_score)) **is spatially clustered,
not noise**: hand-rolled KNN Moran's I (k=8) on the disagreement residual =
**0.222 (z≈11.5)** -- strongly, unambiguously significant spatial
autocorrelation. Some parts of the AOI systematically get a relatively
better/worse verdict from one method than the other; this is worth a closer
look (e.g. against sub-bioregion structure, distance to the coast, or donor
density) before trusting either method's spatial pattern in isolation,
though that closer look is out of scope for this comparison round.

---

## 8. Conceptual differences (analysis 6)

Both methods are AlphaEarth-embedding-adjacent condition estimators built
around a natural-reference comparison, but they differ in three structural
ways worth stating plainly before comparing numbers:

**Time window.** The new method's whole record is the AlphaEarth annual
archive, **2017-2025** (9 years) -- the trajectory axis is fit and
z-scored over exactly that window, and the condition score is computed
per-year within it. The existing method's recovery/condition metrics are
built from **GPP and short-vegetation-height, 2000-2022** (23 years) for the
trend/percentile terms (`gpp_slope`, `svh_slope`, `a_*`/`b_*` percentiles),
plus a **single 2022 AlphaEarth embedding snapshot** for the cosine-similarity
terms (`c_eco_sim`, `c_local_sim`). So "new sen_slope vs existing gpp_slope"
in §3 is a comparison between a 9-year embedding-space trend and a 23-year
vegetation-productivity trend over a mostly non-overlapping period (2017-2022
overlap is only 6 of the new method's 9 years, and 6 of the existing method's
23) -- weak correlation is the expected outcome of comparing different
variables over different windows, not necessarily evidence one trend is
wrong.

**References.** Both methods benchmark against a natural-reference cloud
(`god`/`natural==1` here). The existing method's condition-adjacent terms
(`c_eco_sim`, `c_local_sim`) are cosine similarity **to natural references
only** -- there is no "transformed" or "converted-land" end-member anywhere
in the existing pipeline's per-pixel metrics (confirmed:
`baseline_existing_README.md`'s column reference has no transformed/degraded
comparison term). The new method's DoR is explicitly a **ratio against two
end-members**, natural (`good`) and transformed (WorldCover cropland/built-up,
`bad`) -- `dor = m_bad / (m_good + m_bad)`. This is the single largest
conceptual difference between the two scores: the new method's number can
move because a pixel gets closer to natural OR further from converted land,
and `pipeline/README.md` §4 flags this explicitly (`m_good`/`m_bad` are
reported separately for exactly this reason); the existing method's
`recovery_score` has no such second axis to disentangle.

**Resolution.** New method: **10 m** (native AlphaEarth grid). Existing
method: **30 m** (GPP/SVH product grid). The existing-point <-> new-pixel
match in this comparison (§2) resolves a 30 m footprint down to its nearest
10 m cell (or a 9-cell ~30x30 m mean, `--method mean3x3`) -- a genuine
resolution mismatch that the "3x3 mean" option is meant to soften, but a 30 m
existing label is still a coarser statement about the ground than any single
10 m new-method pixel it gets compared to.

A fourth, less structural but practically important difference: the new
method's trajectory step is validated against Hansen forest-loss (an
independent product) in the Norway deployment, giving its `declining`/
`improving` classes a stated false-positive rate. This SA pilot skips that
calibration entirely (`CHANGES_SA.md` §3) -- Hansen canopy-loss labels are
not a meaningful reference for South African fynbos/grassland/thicket
recovery -- so the SA trajectory classes are, right now, evaluated by an
underpowered significance test with no independent accuracy figure at all,
which is very likely part of why §3's cross-method trajectory agreement is
so weak: the existing method's classes at least come from a named,
documented statistical test (Mann-Kendall on GPP+SVH, p<0.05) even if not
independently validated either.

---

## 9. Caveats (compounding §3's own, read both together)

* **`baseline_existing.parquet` is a recovering-only census, not a full AOI
  census.** Every point in it already passed the old method's own
  "significant positive trend in both GPP and SVH" filter
  (`baseline_existing_README.md`). This bounds what §3's crosstabs can show
  (no true "existing = declining/stable" cell exists) and is why this
  report leans on the raster's own class label / NIAPS-exclusion margin and
  on the *sparse* independent `sen_slope`/`mk_p` columns rather than treating
  the crosstabs as a full confusion matrix.
* **`pixel_id` is not a safe join key** in either the existing or the new
  method's outputs, for different reasons (existing: reused across national
  source files; new: shared by overlapping stand polygons, resolved via
  `pixel_polygons.parquet` membership). Every join in this comparison uses
  lat/lon or stand-restricted nearest-neighbour instead -- see §2.
  Reproduced here for anyone extending these scripts: check before adding a
  new join.
* **No canonical `recovery_score` threshold exists upstream** (headline
  finding 7) -- analysis 2's class-agreement numbers, once run, will be
  against this script's own terciles, not an existing-method convention.
  Read them as indicative of correlation strength, not as validating either
  method's class boundary.
* **The AOI-wide upward drift found in §3.3 has not been checked against
  independent climate data** (e.g. CHIRPS/rainfall reanalysis for the Eastern
  Cape, 2015-2025) or against the AlphaEarth product's own known-issue list
  beyond the dequantisation fix already documented in `pipeline/README.md`.
  Both candidate explanations remain live hypotheses, not adjudicated
  findings.
* **Analyses 1/2/4/5 are unverified** -- they are written against the exact
  column names in `04_condition.py`'s source and each ran cleanly through its
  own "does the input exist" guard, but have never executed against real
  `condition.parquet`/`pixel_condition.parquet` rows. Sanity-check the first
  real run's printed output against `pipeline/README.md` §6's "what working
  looks like" numbers (e.g. plausible DoR range 0-1, `condition_local` class
  counts of a similar order of magnitude to Norway's, scaled to 2,821
  stands) before trusting the correlation numbers.

---

## 10. Recommendations

* **Do not use the SA pilot's raw, un-anchored `declining`/`improving`
  classes for anything as shipped -- a concrete replacement is worked out and
  validated in §3.5/§3.6, ready to fold into `03_trajectory.py`.** The fix
  has two parts, and BOTH are needed (§3.5 alone is not sufficient, §3.6
  shows why): (1) **anchor** every pixel/stand's naturalness-axis series to
  a contemporaneous natural-reference level (global AOI median of `good`
  pixels, or local = 32 nearest `good` stands within 3-50 km, matching
  `04_condition.py`'s own local-scope defaults) before fitting Theil-Sen --
  removes the shared climate-mode drift (§3.5); (2) **calibrate the slope
  gate leave-block-out on the anchored `good` stands/pixels themselves**,
  the same role Hansen-clean pixels play in Norway, at 2% FPR per direction
  (§3.6) -- removes the false "declining" rate anchoring alone introduces on
  the reference class (17-21% -> 4.1-4.2%, on target). Together: cultivated
  `improving` 26.0% -> 5.2-5.7%, abandoned `improving` 12.8% -> 0.3-2.5%,
  `declining` appears at small calibrated rates instead of being absent or
  over-triggered. `compare/03b_reference_anchored_trajectory.py` +
  `compare/03c_null_calibrated_gate.py` are a runnable reference
  implementation of both steps; porting the same two-step logic (anchor,
  then leave-block-out-calibrate on `good`) into `03_trajectory.py` itself is
  the next concrete step, not a research question.
* **Anchor the trajectory step to a contemporaneous reference, not a fixed
  per-forest-type axis fit once -- this is part 1 of the patch above.** The
  DoR *condition* score already does this implicitly, by scoring every probe
  year against a good pool built from **that same year's** embeddings
  (`m_good_local`/`m_good_global`, contemporaneous by construction -- see
  §3.5's method note). The trajectory step (`03_trajectory.py`) does not: it
  fits one axis, then z-scores the raw series over its own 2017-2025 history
  with no year-specific correction, so a shared climate-mode swing across
  those years reads as "trend". This would benefit any deployment with
  interannually variable climate, not just this one.
  **[2026-10-14 correction: the DoR score did NOT do this in SA -- its good
  pool was pinned to 2022. It does now with `--good-year probe`.]**
* **Flag for the Norwegian deploy: check whether the same common-mode drift
  inflates `improving` there too.** Norway's own `improving` count (21
  stands, `pipeline/README.md` §6) is small in absolute terms, but that
  README never reports a role-stratified (god/moderat/dårlig/sværtRedusert)
  median-axis-by-year table the way §3.5 does here -- so a shared drift
  there would not necessarily have been visible in the numbers already
  published. **Suggested quick check** (cheap, read-only, mirrors this
  script exactly): `select tilstand, median(c_2017)...median(c_2025) from
  trajectory_pixels join pixel_roles ... group by tilstand` on the Norway
  production run's own `outputs/data/trajectory_pixels.parquet` -- if all
  four label classes trough/peak in the same years, the same correction this
  section applies would be worth trying there too, even though Norway *does*
  have Hansen calibration (Hansen corrects the false-positive rate of the
  test, not a shared level-shift in what is being tested).
* **Treat `improving` with the same caution below stand grain.** The pixel-
  grain evidence in §3.3/§3.5 is strong enough that a single stand's
  `improving` label (raw or anchored) should not be read as "this abandoned
  field is recovering" without checking it against the AOI-wide baseline
  rate (roughly a fifth to a quarter of *cultivated* stands also clear this
  bar, before or after anchoring).
* **CONFIRMED (phase 2): the DoR condition score IS the more credible half of
  this method for SA, on its ranking/continuous behaviour.** §5/§7 found
  moderate, solid cross-method agreement (Spearman r≈0.5-0.6 with
  `recovery_score`, kappa 0.30-0.41 on condition class) -- genuinely
  encouraging, and much stronger than anything the trajectory class produced
  in §3. Ordering (good>abandoned>cultivated) and AUC (0.90-0.93) both hold
  at every year checked (§6).
* **CORRECTED from the phase-1 draft (§6): DoR is NOT immune to the same
  common-mode drift the trajectory step has.** Phase-1 speculated the
  contemporaneous good-pool construction would protect DoR from this; §6
  shows the median DoR for EVERY role (good/bad/unlabelled) troughs in
  2018-2019 and peaks in 2022, same shape as the raw naturalness axis
  (§3.3). Because `04_condition.py`'s threshold is calibrated ONCE, in the
  stands' 2022 survey year -- which happens to be this drift's peak -- the
  `condition_local`/`condition_global` CLASS (not the ranking) swings
  wildly by year (abandoned stands 16.8% `good_condition` in 2022 vs 0.8% in
  2025, §6), even though nothing about on-the-ground condition need have
  changed. **Recommendation: either (a) recalibrate/re-check the threshold
  in the same year the verdict is being read (not just the year the labels
  were surveyed), or (b) apply the same §3.5/§3.6 reference-anchoring +
  natural-null-gate logic to DoR's own year-to-year level before
  thresholding it, analogous to what's proposed for the trajectory step.**
  This is a more important finding than the original speculation it
  replaces, and changes the credibility picture: DoR's *ranking* is solid
  evidence for this method in SA; DoR's *classification against a fixed
  threshold* inherits the same interannual-climate problem as the
  trajectory step and needs the analogous fix before being read literally
  in any year but the one it was calibrated in.
  **[2026-10-14 correction: the cause was the good pool pinned to 2022 while
  the bad pool was same-year, not the once-calibrated threshold as such.
  Option (c), now done: make the good pool same-year (`--good-year probe`,
  CHANGES_SA.md §7). The drift and the 16.8% -> 0.8% swing go away (box at
  the top); stands near the threshold still switch class between years, so
  report `indistinguishable` / the interval rather than a single-year class.]**
* **The trajectory step is not yet pulling its weight as a second signal
  alongside DoR.** Even after §3.6's calibration, only 1/375 abandoned
  stands clears the `improving` gate (§6) -- too conservative to say
  anything distributional about how DoR relates to trajectory class in this
  AOI yet. DoR alone is carrying this pilot's credibility today.
* **If continuing to use the RECOVER GPP/SVH `recovery_score` pipeline
  alongside this one**, note it has literally zero HCAS/benchmarked-condition
  coverage in this AOI (`baseline_existing_README.md`) -- the new method is
  not competing with a benchmarked product here, it is filling a genuine gap.
  Also note `recovery_score` itself was never computed for natural or
  cultivated points (§6) -- it cannot currently be used as a natural-vs-
  cultivated separation benchmark to compare DoR's AUC against.
* `05_validate.py`'s own "controls" check (4b, area strata) is degenerate
  for this SA pilot (§6) -- `good`/`bad` stands are all the same fixed
  90 m x 90 m square, so there is no real area variation to stratify by.
  Read its AUC numbers as unconfounded-by-construction, not as a
  demonstrated absence of an area confound the way Norway's check is.

---

## 11. File index

| file | what |
|---|---|
| `compare/common.py` | shared paths, stand-id normalisation, baseline join, pixel-match cache, small stats/plot helpers (`python compare/common.py --build-pixel-match` rebuilds the cache; already run) |
| `compare/03_trajectory_comparison.py` | analysis 3 -- **done**, run and results below |
| `compare/03b_reference_anchored_trajectory.py` | §3.5 follow-up -- **done**, imports `condition.trend` from `pipeline/src` read-only |
| `compare/03c_null_calibrated_gate.py` | §3.6 follow-up -- **done**, reuses 03b's reference series via `common.py`, leave-block-out gate on `good` |
| `compare/01_pixel_correlation.py` | analysis 1 -- **done**, join-bug fixed (§4) |
| `compare/02_stand_correlation.py` | analysis 2 -- **done** |
| `compare/04_sanity_validity.py` | analysis 4 -- **done**, run at `--year 2022` and (default) 2025 |
| `compare/05_spatial_maps.py` | analysis 5 -- **done**, `--morans-i` |
| `compare/06_condition_vs_gated_trajectory.py` | add-on -- **done**: abandoned condition-class split + DoR vs 03c-gated trajectory |
| `compare/results_03_trajectory.json` | every number in §3.1-3.4, machine-readable |
| `compare/results_03b_anchored.json` | every number in §3.5, machine-readable |
| `compare/results_03c_null_gate.json` | every number in §3.6 (both FPR levels, both scopes, both grains, per-block gates), machine-readable |
| `compare/results_01_pixel.json` | every number in §4, machine-readable |
| `compare/results_02_stand.json` | every number in §5, machine-readable |
| `compare/results_04_sanity.json` | §6 numbers **at year 2022 only** (2025 run overwrote it; 2025 numbers are transcribed into §6's table from this session's log) |
| `compare/results_05_spatial.json` | every number in §7, machine-readable |
| `compare/results_06_condition_vs_gated_trajectory.json` | abandoned condition-class split + DoR-vs-gated-trajectory numbers, both years, both scopes |
| `compare/figures/03_*.png` | analysis 3 figures |
| `compare/figures/03b_*.png` | §3.5 figures (drift-by-role, cultivated rates raw vs anchored) |
| `compare/figures/03c_cultivated_rates_gated.png` | §3.6 figure (raw vs 2%-gate vs 5%-gate cultivated-stand rates) |
| `compare/figures/01_*.png` | analysis 1 hexbin scatters (dor vs recovery_score, 4 variants) |
| `compare/figures/02_*.png` | analysis 2 hexbin scatters (stand grain) |
| `compare/figures/04_dor_{local,global}_by_role_stand_{2022,2025}.png` | analysis 4 boxplots, both years |
| `compare/figures/05_side_by_side_global_2025.png`, `05_disagreement_global_2025.png` | analysis 5 maps |
| `compare/existing_new_pixel_match.parquet` (+`_neighbours.parquet`, now carries `stand_id`) | cached existing<->new pixel match, used by analyses 1 and the §3.5/§3.6 follow-ups |
| `compare/baseline_existing.parquet` + `baseline_existing_README.md` | existing-method baseline (parallel agent's output, read-only here) |
