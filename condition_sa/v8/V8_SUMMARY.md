# v8 — deployed condition score: definition, deployment and evaluation

Status 2026-10-15. Numbers are from `results/` and `logs/logs_*.log`; script names are in this folder unless a path is given.

## 0. FINAL deployed version (2026-10-17)

The final v8 has two steps:

1. **Raw score.** The raw v8 DoR described in section 1: the mean of the converted-land, adjacent-bioregion and core-NIAPS DoRs against the stable-natural good pool.
2. **Calibration to 0..1.** The raw score is mapped with ClassicHCAS's `calibrate()`: a monotone Hermite spline, R `splinefun(method = "monoH.FC")`, ported in `hcas_calib.py` and checked against R 4.5.
   - It uses one national set of knots per year.
   - The x knots are the national sample's raw scores in the reported bioregions: the 0.1st percentile, the median of cropland + built-up, the median of the stable naturals, and the 99.9th percentile.
   - The y knots are (0, 0.101, 0.944, 1). The result is clipped to [0, 1].
   - The knots are stored in `results/v8_final_calibration_<year>.json`.

Because the calibration is monotone and national, rankings and AUCs are those of the raw v8.

- **Code:** `deploy.py` (`score_final`, `fit_final_calibration`, `calibrate_final`).
- **Run:** `37_v8_final.py <years>`. It writes `results/v8_final/<year>_<cell>.parquet` for every abandoned pixel and `results/v8_final_national_<year>.parquet` for the sample points. Columns: `dor` (raw), `v8` (final), and `reported` (False on the SKIP list).
- **Reports:** `29_abandoned_report.py` and `31_trajectory_box.py` read the final score.
- **Choosing the calibration:** `33_rescale.py` compares the calibration options (A anchored, B logistic, C/C_nat HCAS spline).

## 1. What v8 is

A reference-based "degree of recovery" (DoR) per probe point or pixel, computed from AlphaEarth (AEF) 64-d
annual embeddings. A probe is scored by how close it is to a **good** reference pool relative to a **bad** one.

**Reference pools (per bioregion)**
- **Good:** natural points (SANLC 2022 class 1, model `natural == 1`, not abandoned) whose inter-annual change
  `iav` is below the **2nd percentile of `iav` among that bioregion's cropland points** ("cropland-calibrated
  stable naturals"). `iav` = mean over 2017-2025 of `1 - cos(unit yearly embedding, unit multi-year mean)`.
- **Bad end:** the mean of three DoRs against the same good pool, each weight 1:
  1. converted land (cropland + built-up points of the bioregion);
  2. natural points of **adjacent bioregions**, at least 10 km from a boundary (cap 2,000);
  3. **core NIAPS** points of the bioregion (`niaps_frac3 == 1` in a 3x3 window), **only if the bioregion has >= 25**;
     otherwise this term is dropped and the bad end is converted + adjacent.

**Score**
- Space: shrunk-whitened (shrink 0.2) cosine, whitener fitted on the bioregion's natural + abandoned points;
  2022 embedding for probes and references. In the evaluation the whitener (and the adjacent-bioregion selection made in
  its space) is refitted **for every held-out fold** on the points outside that fold; a deployed score uses one fit on all.
- `m` = mean cosine distance to the k = 25 nearest references; `DoR = m_bad / (m_good + m_bad)`.
- Every reference within 3 km of a probe is removed from every pool (also keeps a scored point out of its own pool).

## 2. Data and sampling (final: `data/national_points_v3.parquet`, 352,599 points)

| Part | Points | How chosen |
|---|---|---|
| Original national sample | 61,877 | 30 random 10 km blocks per bioregion (blocks with an abandoned candidate); candidates = notebook FSCS + `ref_samples` (`national/04_extract_aef.py --scope sample`) |
| Round 1 | 244,784 | 2,376 further real AEF blocks, spatially balanced (GRTS-type) random order per bioregion, added until counts met (`national/11_plan_sample2.py`); every candidate in a block extracted |
| Round 2 | 45,938 | 140 blocks in bioregions 15, 23, 68, 73, 76, 77 whose candidate pool was used up; new 240 m raster grid points, roles from rasters, `source = raster_sanlc1` (`national/13_raster_candidates.py`) |

- Roles: abandoned = `sec_nat_1990rc == 10`; good = natural; bad = SANLC 4 or 5 (`cultivated_test` = class 5).
  **Round-2 naturals have no model `natural` flag** (it does not exist for new locations), so they are slightly looser.
- Targets per bioregion for acquisition: >= 500 expected stable naturals, >= 500 cropland, >= 200 abandoned, >= 20 blocks,
  or the frame runs out. Kept shares used for planning were estimates in round 1 and measured values in round 2.
- Extraction: `aef_loader_plus` against Source Cooperative (`national/12_extract_sample2.py`), shards per year x tile,
  resumable. Throughput was limited by bandwidth (about 6.5 MB/s), not concurrency; round 1 took about 15 h of runtime.

## 3. Deployment: what exists and what does not

- **Exists:** point-grain scoring and evaluation in every bioregion (`25_deploy_all_bioregions.py`), the thicket
  condition test (`24_niaps_weights.py`), and the SA pilot pipeline for pixels/stands (`pipeline/`, `outputs/`).
- **Does not exist yet:** a national per-pixel v8 map. Nothing in this folder scores the full raster.
- **Bioregions not scored (9):** 5, 17, 18, 32, 33, 38, 65, 82, 88. Gate: >= 40 natural, >= 40 cropland, >= 20 abandoned.

  | Bioregion | Cropland / abandoned | Missing | Fix |
  |---|---|---|---|
  | 17 | 36 / 34 | cropland | more cropland (>= 250-500) |
  | 38, 65 | 15 / 87, 16 / 39 | cropland | more cropland |
  | 82, 88 | 57 / 14, 49 / 2 | abandoned only | drop the abandoned gate for scoring; evaluate against borrowed or natural+cropland raking |
  | 18, 33 | 6 / 1, 4 / 5 | both | more cropland + drop abandoned gate |
  | 5, 32 | 0 / 0 | both; only 63 / 159 naturals | likely no agriculture: leave unscored (5 is also below the 66-row whitener minimum) |

  Abandoned points are not used by the score itself (they are ~9% of the whitener fit set); they feed the gate and the
  knndm / TWCV evaluation. No more abandoned points can be obtained, more cropland can.
- **Fallback (pre-specified, not yet applied in a deployed map):** bioregions with < 500 cropland points use
  adjacent-bioregion cropland for the stability cut. Supporting numbers: the share of naturals kept by the 2% cut has a
  relative error of 40% with 40 cropland points, 18% with 250, 12% with 500 and 9% with 1,000 (small samples keep too
  many naturals: +6.8 / +1.1 / +0.7 / +0.2 points of bias).
- **Not run for now (`SKIP` in `25_deploy_all_bioregions.py`; `V8_NOSKIP=1` runs them).** Ids refer to the v3 sample;
  re-derive them if the sample changes.

  | Bioregions | Why | To fix |
  |---|---|---|
  | 5, 17, 18, 32, 33, 38, 65, 82, 88 | gate failure (table above) | more cropland; abandoned gate / evaluation target |
  | 11, 30, 86 | TWCV effective sample size 0.22 / 0.23 / 0.05 (< 0.3): weighted AUC unreliable | more labelled coverage near the abandoned points, or a different weighting target |
  | 28, 29, 74 | expected stable naturals 494 / 279 / 448 (< 500) after the 2% cut | more naturals; or the cropland fallback |

  A region is also refused if any fold's whitener fit would have < 500 rows (`MIN_WHITEN`); none of the 27 run is close.
  Bioregion 86 also has 411 stable naturals, so it appears under both reasons. 27 rows run (26 bioregions + the thicket blocks).

Reproduce (from `code/condition_sa`, `pixi run python ...`):
```
national/11_plan_sample2.py            # round 1 block plan
national/12_extract_sample2.py --round 1 --shards 14 --concurrency 64
national/13_raster_candidates.py       # round 2 candidates + plan
national/12_extract_sample2.py --round 2 --shards 14 --concurrency 64
v8/00d_merge_sample2.py 1              # -> national_points_v2, niaps_national_v2
v8/00d_merge_sample2.py 2              # -> national_points_v3, niaps_national_v3
V8_SUFFIX=_v3 python v8/25_deploy_all_bioregions.py     # ~1.5 min with the fold cache warm, ~4.5 min cold -> results/deploy_all_bioregions_v3_oofw.parquet
```
Optional: `V8_ONLY=15,23` limits bioregions, `V8_PROBE_SOURCE=candidate` scores only original-candidate probes,
`V8_TAG` adds a suffix to the output names.

## 4. Evaluation

**A. Thicket condition test (expert labels)** — `24_niaps_weights.py`, `11_frozen_test.py`
- 2,353 SBAPP training plots; independent test = expert-consensus points that are not training plots
  (640 intact / 493 moderate / 699 severe). J = mean of the three class-pair AUCs over the three thicket types.
- Deployed v8: **J_test = 0.724**, J_train = 0.835 (intact-severe 0.816, intact-moderate 0.690, moderate-severe 0.666).
- Same design without NIAPS: J = 0.756; the NIAPS term costs -0.032 [-0.038, -0.027] (paired 5 km-cell bootstrap).
  F2 (stable quarter vs converted + 10% unstable) scores 0.765.
- The thicket classes measure **grazing only** (invasives are ignored), so part of the NIAPS cost is a labelling effect.

**B. National separation check (natural vs cropland)** — `25_deploy_all_bioregions.py`
- Out of fold. knndm geographic folds (10) of the labelled points matched to the bioregion's abandoned points;
  **TWCV raking weights** (Brenning & Suesse 2026, `knndm.twcv_weights`, shrink 0.2) rake the held-out points to the
  abandoned points' prediction-distance distribution. Metric: weighted AUC.
- Per held-out fold, the cropland cut, the pools and the NIAPS points use the other folds only.
- Probes: all cropland points + up to 6,000 natural points per bioregion. Intervals: bootstrap of 10 km cells (300 draws).
- Rules: `baseline` (all natural vs converted), `v8` (strict; NaN if < 100 stable naturals in a fold), `v8_floor`
  (the 100 quietest naturals instead).
- This is a **separation check, not a condition validation**: these bioregions have no condition plots, and a
  stability cut is partly circular on `iav`.

**Results on the final sample (33 rows: 32 bioregions + Albany Thicket blocks)**

| | Original | + round 1 | + round 2 |
|---|---|---|---|
| Scored by strict v8 | 24 / 30 | 32 / 33 | 33 / 33 |
| Median AUC, baseline | 0.985 | 0.985 | 0.983 |
| Median AUC, v8 | 0.963 | 0.957 | 0.955 |
| Median change vs baseline | -0.024 | -0.031 | -0.026 |
| Better / worse than baseline | 2 / 22 | 0 / 32 | 0 / 33 |
| Worst v8 AUC | 0.711 (bio 87) | 0.768 (bio 29) | 0.761 (bio 29) |

Largest losses now: 29 (0.976 -> 0.761), 23 (0.971 -> 0.836), 15 (0.914 -> 0.840), 28, 11, 87. Smallest: 71, 80, 40, 20.

**Out-of-fold whitener, 19 bioregions + thicket blocks (earlier check, unoptimised code):** v8 AUC moved by -0.007 to +0.002
against the whitener fitted before the folds; baseline by <= 0.001. Median v8 minus baseline stayed about -0.033 and v8 was worse
than baseline in all 20. Out-of-fold fitting is now the design of the evaluation.

**Whitener size.** Fitting on n random rows of a bioregion (9 bioregions, 10 reps) against the fit on all rows: distance rank
correlation 0.93 (n = 100), 0.97 (300), 0.984 (500), 0.993 (1,000), 0.999 (3,000); the natural-vs-cropland AUC loss is
0.002 / 0.0005 / 0.0002 / 0.0002 / 0. Hard minimum 66 rows (p + 2). The AUC is a weak probe of whitener quality
(full whitener vs raw cosine: -0.004 to +0.015), so the rank correlation is the one to trust.

## 5. What drives the losses
- The 2% cut keeps 5-25% of naturals in the worst bioregions (rank correlation of kept share with the AUC change: +0.68;
  cropland-to-natural `iav` ratio: +0.64). Where cropland is far noisier than natural land the cut costs almost nothing.
- Adjacent-bioregion naturals as a bad end cost about -0.024 median AUC on their own (`23_crop_calibrated_national.py`).
- More samples fixed coverage (scoring, minimum baseline AUC 0.888 -> 0.914) but not the loss, so the cause is the
  score definition, not sample size.

## 6. Known limitations
- No bioregion shows v8 beating the baseline for natural-vs-cropland; the thicket test is the only evidence for v8's
  condition-ranking benefit, and its labels reflect grazing only.
- Round-2 bioregions (15, 23, 68, 76, 77) lost baseline AUC after the new points; scoring only the original-candidate
  probes largely restores it (15: 0.956, 23: 0.979, 76: 0.997, 77: 0.984), so most of the drop is harder probes
  (raster grid naturals next to fields, no `natural` flag); the extra references cost a little in 15 and 23.
- TWCV effective sample size is < 0.3 in bioregions 11, 30, 86 (0.22, 0.23, 0.05): treat those scores with caution.
- Stable naturals still below 500 in 29 (279), 86 (411), 74 (448), 28 (494); 30 is at 500.
- Bioregions 76 and 68 are small or cropland-dominated; bioregion 23 keeps only about 9% of its naturals.
- Whitening and adjacent-pool selection are fitted before the folds and built-up points carry no fold, so the
  evaluation is partly transductive.

## 7. Speed (same values)
Full evaluation, 27 rows: 344 s before, 90 s after (fold cache warm; 265 s cold), on the out-of-fold design, no profiler.
Point estimates (AUCs, shares, ESS, kept share) are bit-identical on all 81 rows (27 x 3 rules); interval bounds differ by <= 4e-14.
- Bootstrap AUC: sort once, a resample is a vector of per-cell multiplicities (was 24,000 sklearn calls, 28% of the run). Same rng draws.
- knndm folds + TWCV weights cached in `data/fold_cache/` (key: coordinates with dtype/shape, seed, knndm + fold-builder source hash,
  numpy / scipy versions; atomic write). Folds were 50% of the run. Delete the folder after changing knndm's compiled parts.
- Unit-row caching for the whitener application; `v8_floor` reuses `v8` when the 2% cut leaves >= 100 stable naturals.
- Not done (profile says < 10% each, and the run is now 90 s): sharing one similarity matrix between the good pool and its
  stable subset, replaying only `D10_adj` in `select_other` (every capped spec consumes the shared rng), vectorising the
  exclusion loop in `topk`.
- **Shared rng:** one generator runs through all bioregions, so a bioregion's random caps (probe subsample, adjacent pool) depend on
  which bioregions ran before it. The SKIP list therefore shifts these draws; per-bioregion seeds would remove that and allow
  process-level parallelism but change the numbers slightly (not applied).
- Reviewed by Codex (gpt-6.1-sol) and agy (gemini-3.8-flash-high) on throwaway copies; both confirmed the three speed-ups and
  raised the cache-key / atomic-write, whitener-minimum, SKIP-list and shared-rng points above, which were fixed or documented.

## 8. Files
- Results: `results/deploy_all_bioregions{,_v2,_v3,_v3_candprobe}.parquet|json`, `results/niaps_weights.json`,
  `results/frozen_test.json`; logs `logs/logs_25*.log`, `logs/logs_24.log`.
- Findings narrative: `FINDINGS.md`; sampling logs: `../national/logs/11_*, 12_*, 13_*`.
- Sampling products: `../national/data/aef/sample2/` (`ledger.parquet`, `ledger_r2.parquet`, `plan_summary*.csv`,
  `r1/`, `r2/`).
