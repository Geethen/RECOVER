# v8 — better intact references and better separability for the DoR

Report page: `report/v8_report.html` (built by `07_build_report.py`).

All numbers: 2,353 SBAPP RF training plots (804 intact / 709 moderate / 840 severe),
scored out of fold with 10 geographic knndm folds matched to the national points of the
thicket blocks (W = 4,694, hierarchical). Reference pools: national points in bioregion 20
(34,155 natural, 4,017 converted). 3 km exclusion around every probe in every reference pool
and in every fitted part of a score (means, covariance, anchors). Label-using methods, their
cut points and the nested config choice drop plots within 3 km of the held-out fold. No
expert-consensus labels are used. Not removed: whitening and the label-free selection scores
use the full national pool; the national blocks were extracted around expert + training plot
locations (locations only). Stability (iav) uses 2017-2025 unless stated.

Metrics: AUC intact vs severe (auc_is), Spearman with the class order (rho3), Cohen's d intact
vs severe (native scale and percentile scale), 3-class balanced accuracy (bacc3).

## 1. Which natural points make good intact references (label-free scores)
| good pool | bad pool | scorer | auc_is | rho3 | d | bacc3 |
|---|---|---|---|---|---|---|
| all natural (baseline) | converted | DoR | 0.846 | 0.524 | 1.38 | 0.552 |
| top 25% least inter-annual change (iav) | converted | DoR | 0.927 | 0.679 | 2.00 | 0.632 |
| matched random 25% (same 10 km cells), 10 draws | converted | DoR | 0.883 | 0.596 | 1.62 | |
| top 25% m_bad ranked among naturals within 10 km | converted | DoR | 0.897 | 0.612 | 1.71 | 0.552 |
| iav top 50% AND local-rank m_bad top 50% | converted + 10% most variable naturals | DoR | 0.944 | 0.705 | 2.23 | 0.625 |
| iav top 25% | converted + 10% most variable naturals | DoR | 0.948 | 0.721 | 2.36 | 0.658 (buffered) |
| same, iav from 2017-2021 only | | DoR | 0.913 | 0.647 | 1.96 | |
| same, iav from 2017-2022 | | DoR | 0.922 | 0.664 | 2.05 | |
| all natural | converted + matched random 10% | DoR | 0.816 | 0.474 | 1.13 | |
| all natural | converted | axis (centroid line) | 0.653 | 0.213 | 0.60 | 0.380 |

Nested choice (config chosen on the other folds, 3 km buffer, mean of per-fold metrics):
278 candidates -> auc_is 0.951, rho3 0.707 (same config in 10/10 folds); with the 30 round-3
candidates -> 0.942 / 0.693 (three different winners). Baseline on the same basis 0.855 / 0.542.
The rules were developed while looking at these plots; an untouched test set is still needed.

By thicket group (rho3, baseline -> best): arid 0.52 -> 0.74, valley 0.59 -> 0.71, mesic 0.69 -> 0.67.
The second (variable-natural) bad end helps arid and valley, not mesic.

Did not help: bioregion-wide m_bad top-q (0.48-0.49), self-training along the natural-vs-converted
line (AUC 0.66, rho3 0.22), remoteness from cropland (0.42-0.46), embedding density (0.54), dropping NIAPS
invaded points (0.50), two-stage "same-type then most natural" pools (0.53-0.55), percentile-averaging DoR
with the probe's own iav (<= 0.66), self-training from the best pools (0.70, no gain), joint space of
mean embedding + 2019->2022 change vector (0.72, no gain for DoR).
Local scope (nearest 1,920 naturals 3-50 km) beats bioregion-wide pools in 51 of 135 matched
configurations; median difference -0.013 rho3.
Multi-year (2017-2025) mean embeddings: rho3 rises in 125 of 153 configurations (median +0.02);
not for the plain centroid line.

## 2. Scorer: kNN ratio (DoR) vs centroid line (axis) vs Fisher line (LDA)
rho3 / d native / d percentile-scale
| references | DoR | axis | LDA |
|---|---|---|---|
| national all vs converted | 0.52 / 1.38 / 1.50 | 0.21 / 0.60 / 0.54 | 0.37 / 0.97 / 0.96 |
| best label-free pools | 0.71 / 2.23 / 2.49 | 0.61 / 1.78 / 1.91 | 0.63 / 1.90 / 2.01 |
| intact vs severe plots (per EFG, OOF) | 0.84 / 3.59 / 3.98 | 0.82 / 3.78 / 3.75 | 0.85 / 4.64 / 4.22 |
| RF-selected national refs (hybrid) | 0.84 / 4.00 / 3.97 | 0.83 / 3.98 / 3.94 | 0.85 / 4.27 / 4.17 |
| RF p(intact), 3 classes, per EFG | 0.82 / 3.48 / 3.77 | | |

Nested, buffered 3-class balanced accuracy: LDA hybrid 0.754, LDA oracle 0.742, RF arg-max 0.730,
DoR hybrid 0.726, DoR oracle 0.721, RF p(intact) cut points 0.715, axis oracle 0.714. No paired
interval: read the top as level. Moderate recall 0.46-0.56 for every method.

## 3. Sensitivity to which / how many references (02_stability.py)
Plot references (n per class per EFG, 10 draws): at n = 25 DoR / axis / LDA AUC 0.984 / 0.987 /
0.986, draw-to-draw Spearman 0.96 / 0.94 / 0.86; at n >= 200 all >= 0.99 and stability >= 0.99;
d grows with n for LDA (3.45 -> 4.64) more than DoR (3.12 -> 3.59) or axis (3.49 -> 3.77).
West-only vs east-only plot refs: Spearman 0.88 / 0.86 / 0.90. So the line is not less sensitive
to which references are drawn; its benefit is separation with large, well-chosen pools.
National references: axis least stable (0.63 at n = 100; west vs east 0.23); DoR most stable at
n = 100, LDA at n >= 500. (The bacc3 columns of stability_*.parquet are NOT nested; do not use.)

## 4. How many labels (03_fewlabels.py, 5 draws, EFGs pooled)
With 10 intact + 10 severe plots: oracle DoR rho3 0.747, hybrid LDA 0.772 (AUC 0.978);
25 per class: hybrid LDA 0.816; full: 0.846. Binary RF on the same plots: 0.676 at 10, 0.761 at 25.

## Reviews
Codex (gpt-6.1-sol) x2 and agy (gemini-3.8-flash-high) x2, read-only (agy on copies, hashes
checked unchanged). See the report's review table for what was fixed.

## 5. Natural vs cropland, out of fold, per bioregion (08_good_vs_bad.py)
National block sample (29 bioregions with >= 40 natural, >= 40 cropland, >= 20 abandoned points)
plus the Albany Thicket blocks. knndm geographic folds of natural + cropland points matched to the
abandoned points; TWCV weights (knndm.twcv_weights, distance balanced at quintiles, shrink 0.2).
Rules pick from the other folds' natural points only. TWCV-weighted AUC, change vs baseline (DoR):
stable quarter median -0.004 (better 5 / worse 21), converted + 10% most variable naturals -0.002
(6 / 21), both -0.012 (3 / 26), both with 2017-2021 stability -0.011 (4 / 24); all Wilcoxon p < 0.03.
Fisher line loses more (both: median -0.053). Baseline AUC 0.89-0.998; with both rules 0.89-0.997.
Gains only in bioregions 23, 77, 80. Bioregion 76 (73 natural points) cannot form a stable quarter.
Conclusion: the rules sharpen condition within natural land at a small cost to natural-vs-converted
separation; keep the plain pools for the natural/converted map.

## 6. Testing the recommendation: two-stage score (08 rule "two_stage", 09_two_stage_thicket.py)
Gate = plain-pool DoR >= Youden threshold (natural vs cropland); passing points ranked by the rules
(stable quarter vs converted + 10% most variable naturals); gated-out points rank below all passing.
Good/poor verdict identical to the current one by construction.
Thicket plots (gate fitted on bio-20 national natural vs cropland, no plot labels):
  current: rho3 0.524, auc_is 0.846, bacc3 0.550, AUC severe vs converted 0.938
  rules only: 0.721 / 0.948 / 0.658 / 0.837
  two-stage: 0.703 / 0.941 / 0.650 / 0.934
  gated out: intact 2%, moderate 14%, severe 31%, cropland 96%.
Bioregions (TWCV AUC natural vs cropland): two-stage median -0.0015 (largest -0.013, bio 15),
better 7 / worse 21, Wilcoxon p = 0.04; rules alone -0.012 (largest -0.064).

## 7. Which bioregions gain, and other-bioregion naturals as a bad end (08, 09b)
Gainers (natural vs cropland, TWCV AUC): Alluvial Vegetation (23), Karoo Renosterveld (80), East Coast
Renosterveld (77) with both rules; + W Fynbos-Renosterveld (71), Sub-Escarpment Grassland (29) with the
two-stage score. Largest losses: Mopane, Succulent Karoo, Upper Karoo, Central Bushveld, Namaqualand
Hardeveld, Albany Thicket blocks. Spearman of the both-rules change with bioregion properties (30 regions):
natural points -0.47, cropland points +0.45, natural embedding spread -0.46, natural iav -0.33.
Reading: in extensive, mostly natural, rainfall-driven landscapes year-to-year change is natural, so the
"variable" natural points are healthy; in fragmented crop-dominated ones they are more likely old fields /
edges. Natural vs cropland is not a condition measure; these bioregions have no condition plots.
Other-bioregion naturals as bad end: thicket plots rho3 0.524 -> 0.572 (neighbours <= 50 km) / 0.585 (any);
on top of the stability rules 0.721 -> 0.726. Natural vs cropland: worse in 30/30 regions, median -0.063
(neighbours), -0.030 (any); in the two-stage score -0.010. Not recommended.
Data note: bioregions_30m.json lists id 20 for both Albany Thicket and Sub-Escarpment Savanna (also id 30).

## 7. Reference-only score, no converted end-member (10_reference_only.py, 2026-10-13)
m_good alone (k = 25, 3 km exclusion), as a percentile of the references' own leave-3-km-out
m_good ("as typical as X% of reference sites"); local (30 km) and global nulls; centroid distance.
Thicket plots, rho3 / auc_is / AUC severe vs converted:
  DoR all vs converted 0.524 / 0.846 / 0.938; DoR stable25 vs conv+unstable10 0.721 / 0.948 / 0.837
  ref-only all 0.327 / 0.728 / 0.563; ref-only stable25 0.688 / 0.930 / 0.573; centroid (all) -0.03.
Natural vs cropland, 30 bioregion runs (TWCV AUC): DoR median 0.985 (min 0.89); ref-only all 0.845
(min 0.48), worse in 30/30; ref-only stable25 0.805; centroid 0.923.
Percentile calibration holds on natural points (5.2% of held-out naturals below 0.05, nominal 5%),
but only 40% (median) of cropland points fall below 0.05.
Conclusion: the converted end-member carries most of the separation; do not drop it. The
percentile is still the interpretable way to report m_good alongside DoR.

## 8. Frozen methods on an untouched test set (11_frozen_test.py, 2026-10-13)
Test: expert-consensus thicket points that are not training plots (640 intact / 493 moderate /
699 severe / 305 transformed); no v8 script had read them. Method list fixed before section 7's
results were seen. Intervals: 1,000 bootstraps of 5 km cells (n cells in frozen_test.json).
| method | test rho3 [95%] | test auc_is | AUC severe vs transformed | bacc3 (cuts from training plots) | training-plot rho3 |
|---|---|---|---|---|---|
| F1 DoR all vs converted | 0.177 [0.12, 0.24] | 0.622 | 0.944 | 0.386 | 0.524 |
| F2 DoR stable25 vs conv+unstable10 | 0.483 [0.43, 0.53] | 0.815 | 0.843 | 0.516 | 0.721 |
| F3 two-stage | 0.439 [0.38, 0.49] | 0.790 | 0.924 | 0.508 | 0.703 |
| F4 ref-only all pct | 0.210 | 0.644 | 0.708 | 0.421 | 0.327 |
| F5 ref-only stable25 pct | 0.485 [0.43, 0.53] | 0.815 | 0.656 | 0.520 | 0.688 |
| S1 RF on training plots (3 km buffered) | 0.697 [0.67, 0.73] | 0.937 | 0.603 | 0.630 | |
| S2 DoR intact vs severe training plots | 0.745 [0.72, 0.77] | 0.958 | 0.636 | | |
Paired difference vs F1 (rho3): F2 +0.26 to +0.35, F3 +0.22 to +0.30, F5 +0.27 to +0.35, S2 +0.51 to +0.62.
Reading: (1) every label-free score loses 0.2-0.35 rho3 on the untouched points, the baseline as much
as the tuned rules, so the training plots are an easier set for label-free scores (clear-cut RF
training examples), not only tuning optimism; (2) the stability rule's gain over the baseline
replicates (CI excludes 0); (3) the label-free ceiling here is ~0.48, far below a DoR built from
labelled plots (0.745), which also beats the RF. Combined with section 4 (10 intact + 10 severe
plots -> rho3 0.75-0.77 on the training plots), a handful of labelled plots per bioregion is worth
more than any label-free selection rule tried. (4) Labelled-plot scores do not separate severe
thicket from transformed land (AUC 0.60-0.64); the converted-pool DoR does (0.92-0.94) -- keep both
layers.

## 9. Natural points from the CORES of other bioregions as a bad end (12_other_cores.py, 2026-10-14)
Core depth = distance to the nearest other bioregion on bioregions_30m.tif at ~1 km, ignoring
azonal units (13, 17, 23, 28, 32) and patches < 25 km2. The national sample sits near boundaries:
median 2.8 km; 13,534 / 8,505 / 4,681 / 2,009 natural points at >= 5 / 10 / 20 / 40 km.
Varied: depth 0-40 km; all / adjacent / 3 most similar (centroid cosine) / non-adjacent bioregions;
500 / 2,000 / 5,000 points; random / most similar half ("hard") / least similar half ("easy");
pooled with converted, or a separate end-member (score = min of the two DoRs); with the
stability rules (S) and in the two-stage score. Re-implementation check: baseline rho3 0.524,
S 0.721, two-stage national median -0.0018 (21/30 worse) -- identical to 01 / 08.
| bad end | thicket rho3 | auc_is | sev vs conv | national median dAUC | better/worse |
|---|---|---|---|---|---|
| current | 0.524 | 0.846 | 0.938 | 0 | |
| + other naturals, any depth | 0.585 | 0.883 | 0.939 | -0.017 | 0/30 |
| + cores >= 10 km | 0.584 | 0.883 | 0.938 | -0.013 | 0/30 |
| + cores >= 40 km | 0.557 | 0.866 | 0.939 | -0.010 | 0/29 |
| + cores >= 10 km, most similar half | 0.605 | 0.892 | 0.938 | -0.016 | 0/30 |
| + cores >= 10 km, least similar half | 0.551 | 0.864 | 0.938 | -0.010 | 1/28 |
| + non-adjacent >= 20 km, least similar | 0.550 | 0.862 | 0.939 | -0.005 | 1/26 |
| + cores >= 10 km, separate end-member | 0.581 | 0.880 | 0.938 | -0.015 | 0/30 |
| S | 0.721 | 0.948 | 0.837 | -0.012 | 3/26 |
| S + adjacent >= 10 km | 0.736 | 0.953 | 0.828 | -0.043 | 0/29 |
| two-stage S | 0.703 | 0.941 | 0.934 | -0.002 | 7/21 |
| two-stage S + adjacent >= 10 km | 0.715 | 0.946 | 0.934 | -0.006 | 5/24 |
Reading: cores do not fix it. Depth does not help the thicket ranking (it falls past 20 km), and
the best selection is the opposite of the idea -- the half most similar to thicket. For natural vs
cropland no variant beats the current pools; deeper / fewer / less similar points only do less
harm because they change less. What helps the thicket ranking (points that look like this
bioregion's naturals) is what costs natural-vs-cropland separation. Not recommended.

## 10. Natural points in NIAPS cells as a bad end (13_niaps_bad.py, 2026-10-14)
NIAPS = niaps_binary_30m.tif (EPSG:4326; sampled by lon/lat -- the agy-1 "wrong CRS" note was not
a real problem). Bio-20 natural pool: 2,120 / 34,155 flagged (own cell), 2,062 dense (>= 5 of 3x3),
3,012 any of 3x3. Training plots in NIAPS cells: intact 14.9%, moderate 14.7%, severe 4.5%;
converted points 0.7%. Flagged naturals' inter-annual change = the rest's (median 0.019 vs 0.019).
| pools (flag = own cell) | rho3 | auc_is | sev vs conv | national dAUC (all / clean) | clean better/worse |
|---|---|---|---|---|---|
| current | 0.524 | 0.846 | 0.938 | 0 | |
| drop flagged from good | 0.507 | 0.836 | 0.939 | -0.0004 / 0.0000 | 1/0 of 7 |
| move flagged to bad | 0.121 | 0.578 | 0.939 | -0.0047 / -0.0022 | 0/5 of 7 |
| move, dense flag | 0.125 | 0.581 | 0.939 | -0.0043 / -0.0010 | 0/3 of 6 |
| move, any of 3x3 | 0.072 | 0.546 | 0.938 | -0.0044 / -0.0027 | 0/6 of 8 |
| add to bad, keep in good | 0.148 | 0.596 | 0.939 | -0.0007 / -0.0001 | 0/3 of 7 |
| random naturals moved (5 draws, same n) | 0.476 (sd 0.035) | 0.818 | 0.935 | -0.0015 / -0.0018 | 0/4 of 7 |
| S (stability rules) | 0.721 | 0.948 | 0.837 | -0.012 | 3/26 of 29 |
| S + flagged moved | 0.628 | 0.895 | 0.843 | -0.015 / -0.015 | 0/7 of 7 |
| two-stage S + flagged moved | 0.618 | 0.893 | 0.935 | -0.0017 / -0.0016 | 0/6 of 7 |
National: only regions with >= 75 flagged naturals (6-8 of 30: 20, 28, 30, 72, 73, 74, thicket
blocks, +15/23 for "any"); "clean" = cropland + naturals with no NIAPS in 3x3.
Reading: in thicket NIAPS cells look like intact dense thicket (3x more common on intact than severe
plots), so moving them to the bad end pulls intact plots down (rho3 0.52 -> 0.12, far below the
random-move control). Nationally it is a small loss, no better than random. Not recommended.

## 11. The axis and the DoR under the forest project's sampling options (14_sampling.py, 14b_ring_subset.py, 2026-10-14)
Source: Geethen_forests/condition/research (engine.py Config, sampling.py, exp.py E49-E56; the
axis came there from the kystlynghei AE-SJ comparison). Argument check -- same in both: unit rows,
shrunk whitener (lambda 0.2) then unit rows, k = 25 cosine k-mean, DoR = m_bad/(m_good+m_bad),
axis = unit(unit(mean G) - unit(mean B)), anchors at the median projection of each pool, unclipped
(forest AXIS = estimator "axis", axis_anchor "median", axis_clip False), 3 km exclusion.
Differences: (1) forest whitener fitted on UNLABELLED pixels only; v8 on natural + abandoned points
(the natural points are the good pool, but carry no condition label); (2) forest caps pools
(60 px/donor, 2,000 global good, 300 bad per probe); v8 uses every point.
Thicket training plots, rho3 (DoR / axis / LDA); plain pools, then stability pools:
| option | plain | stability pools |
|---|---|---|
| current: global, all points | 0.524 / 0.213 / 0.364 | 0.721 / 0.581 / 0.658 |
| whitener on abandoned only (forest rule, 935 pts) | 0.363 / -0.006 / 0.284 | 0.706 / 0.419 / 0.626 |
| whitener fitted on the other half (forest E53) | 0.421 / 0.240 / 0.319 | 0.693 / 0.515 / 0.648 |
| cap good 500 / bad 300 (5 seeds) | 0.443 / 0.290 / 0.395 | 0.673 / 0.581 / 0.633 |
| cap good 2000 / bad 300 (forest caps) | 0.480 / 0.220 / 0.365 | 0.702 / 0.576 / 0.634 |
| cap good 8000 / bad all | 0.518 / 0.211 / 0.380 | 0.721 / 0.581 / 0.658 |
| coverage sample 2000 (fscs) | 0.494 / 0.235 / 0.379 | 0.708 / 0.575 / 0.648 |
| trim outer 25% of both pools | 0.376 / 0.136 / 0.249 | 0.617 / 0.515 / 0.541 |
| exclusion 25 km | 0.527 / 0.294 / 0.363 | 0.716 / 0.566 / 0.643 |
| local: nearest 100 / 500 / 1920 points | 0.357 / 0.413 / 0.483 (axis 0.27/0.25/0.30) | 0.674 / 0.690 / 0.699 (axis 0.59/0.64/0.65) |
| local: random 2000 within 50 km | 0.535 / 0.288 | 0.699 / 0.647 |
| local: random 2000 anywhere | 0.494 / 0.236 | 0.713 / 0.581 |
Own 3-8 km converted ring as bad end (forest E51) scores only plots with >= 25 converted points in
the ring (365 plain / 864 stability); on exactly those plots: plain DoR 0.750 current vs 0.729 ring,
axis 0.624 vs 0.681; stability DoR 0.675 vs 0.605, axis 0.516 vs 0.618.
Reading: the DoR is ahead of the axis under every sampling option; the current all-points pooled
choice is within 0.01 of the best DoR (random 2,000 within 50 km per plot, 0.535). The axis does
NOT gain from more references (kystlynghei's reading): it is best with small or local pools and a
local converted ring -- its centroids then describe one place. The forest whitener rule is worse
here (too few unlabelled points for a 64x64 covariance); an out-of-fold whitener costs 0.10 / 0.03,
so part of the separation is the metric fitted to the locality. Trimming hurts; coverage sampling
= random of the same size; wider exclusion does not hurt the DoR. Consistent with the forest
ledger (E54: axis minus cloud CIs include zero; E55/E56 no compelling replacement).

## 12. Muting elevation (Copernicus GLO-30) before scoring: quick test, bioregion 20, 2025 (36_dem_partial.py, 2026-10-17)
Ridge model of the unit embedding from terrain, fitted on the bioregion's stable naturals, subtracted from every
point (national points, adjacent pool with the target bioregion's model, probes); deployed build/score otherwise
unchanged. A0 reproduces 27_expert_years 2025 (J_test 0.6875). Paired 5 km-cell bootstrap vs A0 on the expert test.
| arm | J_test | dJ vs A0 [95%] | rho(DoR, elev) stable naturals | AUC severe vs transformed |
|---|---|---|---|---|
| A0 deployed | 0.688 | | 0.43 | 0.811 |
| A1 linear | 0.683 | -0.005 [-0.009, 0.000] | 0.32 | 0.813 |
| A1c linear, elev clamped to fit range | 0.687 | -0.001 [-0.005, 0.003] | 0.32 | 0.811 |
| A2 spline | 0.664 | -0.023 [-0.034, -0.013] | 0.39 | 0.834 |
| A2c spline, clamped | 0.669 | -0.018 [-0.028, -0.008] | 0.40 | 0.825 |
| A3 spline + slope + TPI | 0.666 | -0.022 [-0.032, -0.010] | 0.40 | 0.837 |
| C1 spline fitted on all naturals + abandoned | 0.673 | -0.014 [-0.023, -0.005] | 0.38 | 0.799 |
| C2 spline, shuffled elevation | 0.686 | -0.002 [-0.003, -0.000] | 0.43 | 0.814 |
Reading: elevation explains 18% of embedding variance among stable naturals (OOF, 10 km blocks). The expert labels
are associated with elevation (severe minus intact median +203 m Arid, +299 m Valley, +58 m Mesic; -elevation alone
J 0.61), so a J loss cannot separate "removed useful signal" from "removed a confound". A1c: no overall change, but
Arid +0.013 [0.004, 0.022] and Mesic -0.017 [-0.024, -0.010]. Splines cost ~0.02 J and lower the correlation less
than linear. The stable-natural correlation is partly landscape geography (DoR is a distance ratio to converted
land, which sits low in the valleys), not only embedding bias; within expert class it is 0.07-0.11 (A0) -> -0.01-0.06 (A1).
Caveats (Codex, agy reviews): re-unit-normalisation and the whitener refit can reintroduce elevation directions; the
target model applied to the adjacent pool (median ~1,050 m vs ~520 m) is a transfer assumption; one bioregion,
one year, arms A1c/A2c added after seeing A1/A2 (exploratory).
