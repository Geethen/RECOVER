# Supplement charts and expert-M check: draft text (22 Nov 2026)

Status (23 Nov): NOT yet in the manuscript doc (the figure upload to the doc was blocked). Figures are in v8/figures/paper/.
Figs S12–S14 were REDRAWN on 23 Nov from the finished v3_k25 rerun: v8/83a_supp_chart_tables.py builds
results/supp_chart_tables/table_S{1..4}.csv (the 22 Nov doc-text export is kept in _pre_k25_2026-11-22/), then
`pixi run python v8/83_supp_charts.py`. Fig. S15 (expert M) uses the nested_v3 trials and the deployed model; the rerun
does not change it (expert M of the deployed setting: 0.69699 before and after).
Numbering S12–S15 is a suggestion (the doc's supplementary figures end at S11).
Numbers quoted below are the 23 Nov (post-rerun) ones.
Open: 72_supp_tables_md.py still writes the label "Without the four bioregions reported with a caveat" and leaves its
positive-trend cell empty, and writes only 8 of the 12 Table S2 rows; the other four rows come from extra_sensitivity.json
and the caveat positive-trend cell was computed in 83a_ (26 / 25 / 49, 344 kha). Six bioregions are now reported with a
caveat (11, 86, 82, 88 and, since 22 Nov, 30 and 76), so "four" is stale in the doc text and in 72_.

## Fig. S12 (figS_forest_covariates): replaces nothing, sits beside Table S4 and Fig. S9
Caption: Covariates of the near-natural share of old fields, by biome, 2022. Each dot is the odds ratio of the near-natural
share of a 1 km cell for an increase of one standard deviation of the covariate (binomial model per biome, Supplementary
Methods S5; Table S4); lines are 95% intervals from a bootstrap of 50 km blocks. Teal: the interval lies wholly above 1
(more near-natural land where the covariate is higher). Brown: the interval lies wholly below 1. Open grey: the interval
includes 1. n: number of 1 km cells with at least 10 scored old-field pixels. Biomes are ordered by near-natural share,
highest at the top. Intervals are pointwise and exploratory.
Stays in Table S4: cell counts, near-natural share per biome, exact values.
Reading (23 Nov table): natural land within 2 km is wholly above 1 in 5 of 9 biomes (Azonal, Grassland, Indian Ocean Coastal
Belt, Savanna, Succulent Karoo) and wholly below 1 in none; rainfall is wholly below 1 in 3 (Azonal, Nama-Karoo, Succulent
Karoo) and above 1 in 2 (Forest, Indian Ocean Coastal Belt); slope is above 1 in 4 and below 1 in 1. Rainfall in Albany
Thicket is no longer clearly below 1 (0.72, 0.47–1.02), so any sentence in Section 3.3/4.2 that cites the old pattern needs a check.

## Fig. S13 (figS_sensitivity): merges Tables S2 and S3 as a picture; tables stay
Caption: Condition of all scored old fields (a, b) and of positive-trend land (c, d) in 2022 under each sensitivity
setting. (a, c) Settings that change the reference or contrast pools, the stability rule, the scope, the sample or the
trend test (Table S2). (b, d) Thresholds moved by a fixed amount or set to the lowest or highest out-of-fold value (Table
S3). Dashed lines mark, in every panel, the near-natural share and the start of the severely degraded share of the main
analysis. Numbers are percentages of area, rounded separately, so a bar can sum to 99–101%; segments under 7% have no
number. The two trend tests change only the trajectory groups, so their shares of all old fields equal the main analysis.
The 1st percentile stability cut scores 2.91 Mha and the 2nd percentile cut 3.20 Mha (main analysis 3.22 Mha); the setting
without the six caveat bioregions scores 2.36 Mha.
The stability cut is a percentile of the year-to-year variability of cropland in the same bioregion (Section 2.3).
Stays in Tables S2/S3: positive-trend area (kha), scored areas, exact values.

## Fig. S14 (figS_bioregions): condition and evaluation by bioregion; Table S1 stays as the master table
Caption: Condition and evaluation by bioregion, 2022. (a) Share of the scored old-field area in each condition class
(bioregion-wide references), grouped by biome and ordered within each biome by the severely degraded share; scored area
in kha on the right. (b) Nested out-of-fold AUC (95% interval from a bootstrap of 10 km cells) of untransformed land
against cropland, weighted to the old-field points (Supplementary Methods S6); dashed line at 0.90. Asterisks and open
circles: the six bioregions reported with a caveat. South Strandveld, Kalahari Duneveld, West Coast Renosterveld and
Sub-Escarpment Savanna have no AUC (fewer than 20 old-field points). Bioregions without a score are listed in Table S1. Shares
are rounded separately and can sum to 99–101%; segments under 7% have no number. The AUC axis starts at 0.65.
Check against the table (23 Nov numbers): 34 bioregions have shares, and 18 of them have at least 50% severely degraded
old-field area. The agy review of the 22 Nov numbers said 24 of 32 and "Forest the sole exception"; both were wrong then (it
was 23 of 32), and the count has changed since. Six AUCs are below 0.90: Sub-Escarpment Grassland 0.708 (0.660–0.757), Indian
Ocean Coastal Belt 0.796, Alluvial Vegetation 0.817, Drakensberg Grassland 0.853 (caveat), Namaqualand Sandveld 0.860,
Inland Saline Vegetation 0.871.

## Fig. S15 (figS_expert_corr) + new text: expert M against the sub-objectives
Where: Supplementary Methods S6 (after the paragraph on the expert test points and M), one sentence in Section 3.6 or the
S6 results, and a pointer in Section 4.6 (limitations).

Caption: The M of the expert test points compared with the objectives of the parameter selection, across 345 parameter
settings. Each grey dot is one setting evaluated by the nested search (2022, bioregion-wide references). Vertical axis: M
on the 1,832 expert test points of Albany Thicket, which the search never used. Horizontal axes: (a) M on the 2,353
training plots of the thicket condition map; (b–e) median over the other bioregions of (b) the transformed AUC (untransformed
land against cropland and built-up land), (c) the invaded AUC (weighted; untransformed land against core NIAPS points),
(d) the adjacent-bioregion AUC and (e) the decisive share. ρ: Spearman rank correlation, with a 95% interval from 2,000
bootstrap resamples of the settings. Black line: Theil–Sen line. Diamond: the deployed setting.

Supplementary Methods (draft): Expert labels exist only in Albany Thicket. We therefore checked whether the objectives of the
parameter selection, which were measured mostly in other bioregions, agree with the M of the expert test points. We rebuilt
the Albany Thicket model for each of the 345 different settings that the nested search evaluated (17 shared start settings
and the proposals of the five outer folds), with all data of 2022. Each model scored the 1,832 expert test points, and M was
calculated as in this section. The search never read these points. For each setting, we also calculated the M of all 2,353
training plots and, over the bioregions outside Albany Thicket, the median transformed, invaded (weighted) and
adjacent-bioregion AUC and the median decisive share. We calculated the Spearman correlation between the expert M and each
value. The 95% intervals come from 2,000 bootstrap resamples of the settings. The intervals describe the settings that the
search happened to evaluate: the settings are not independent draws, because the search favoured settings near the best
trade-offs, and the intervals leave out the sampling error of the expert points. The model rebuilt for the deployed setting
gave the same expert M as the deployed model (0.697).

Results (draft): Across the 345 settings, the expert M ranged from 0.60 to 0.74 (median 0.71; deployed setting 0.70). The
expert M rose with the training-plot M (Spearman ρ = 0.77; 95% interval 0.72–0.81) and with the decisive share (0.39;
0.29–0.49). The expert M showed no clear relation to the transformed AUC (0.04; −0.07 to 0.14) or to the adjacent-bioregion
AUC (0.09; −0.02 to 0.19), and it fell as the invaded AUC rose (−0.33; −0.43 to −0.23). The invaded AUC and the training-plot M
kept their signs in the settings of every outer fold and in the shared start settings (ρ = −0.16 to −0.53 and 0.65 to 0.92).
Within classes of k, the association with the invaded AUC was weaker (−0.02 to −0.18), and so was the one with the decisive
share (0.05 to 0.36). The objectives trade off within the search (invaded AUC against decisive share, ρ = −0.54; invaded AUC
against adjacent AUC, −0.32), so the correlations describe the settings explored, not the effect of changing one objective
alone.

Numbers (bo/runs/nested_v3/expert_corr_summary.json, expert_corr_groups.json, expert_corr_table.csv; script bo/expert_corr.py):
- Spearman rho, 95% CI (bootstrap over settings): training-plot M +0.77 (0.72–0.81); transformed AUC +0.04 (−0.07–0.14);
  invaded AUC weighted −0.33 (−0.43 to −0.23), unweighted −0.37 (−0.46 to −0.27); adjacent AUC +0.09 (−0.02–0.19);
  decisive share +0.39 (0.29–0.49). Pearson: +0.88, +0.42, −0.28 (weighted), +0.13, +0.48. Including bioregion 20 in the medians
  changes nothing important (invaded −0.42, decisive +0.39).
- Expert M over the settings: 0.601–0.738, median 0.706, SD 0.019. Deployed v3_k25: 0.697 (training-plot M 0.776).
- Among settings (Spearman): invaded vs decisive −0.54; invaded vs adjacent −0.32; transformed vs decisive −0.32;
  transformed vs invaded +0.33; training-plot M vs transformed +0.43.
- Partial Spearman given training-plot M: transformed −0.51, invaded −0.45, adjacent −0.06, decisive +0.51 (exploratory; the
  Codex review advised against stronger readings, and it is not in the draft text).
- Restricted to the 314 settings that meet the optimisation floors: training-plot M +0.74, invaded −0.33, decisive +0.42.
- By provenance: shared start (n 17) / folds 0–4 (n 65–66): training-plot M 0.92 / 0.80, 0.65, 0.66, 0.75, 0.77; invaded
  −0.51 / −0.25, −0.53, −0.16, −0.51, −0.51; decisive 0.31 / 0.14, 0.54, 0.15, 0.57, 0.40; transformed 0.56 / 0.06, −0.15,
  −0.30, 0.02, 0.04; adjacent −0.10 / 0.06, 0.21, 0.32, 0.00, 0.29. By k class (≤20 n 37, 21–35 n 89, >35 n 219): training-plot
  M 0.87, 0.77, 0.75; invaded −0.02, −0.18, −0.17; decisive 0.36, 0.05, 0.10. Leave-one-fold-out ranges: training-plot M
  0.76–0.79, transformed 0.03–0.11, invaded −0.39 to −0.29, adjacent 0.07–0.12, decisive 0.35–0.45.
- Check: recomputed search-plot M equals the logged value for all 345 settings (max difference 0); the rebuilt deployed
  model gives expert M 0.69699 against 0.69699 from deploy.build.

Interpretation notes (for you, not for the paper): the expert labels in Albany Thicket describe grazing condition and ignore
invasion (see memory: thicket labels = grazing only), which may explain why settings that push the invaded AUC up do not
help, and slightly hurt, the thicket M. The finding still bears on the selection rule, which gave priority to the invaded AUC.
Codex review (astra) points: the intervals are descriptive, not calibrated; a sceptic will ask for the within-fold and
within-k results (added above), whether the same pattern holds in a random sample of settings, spatial clustering of the
expert points, and why the deployed setting (expert M 0.697, below the search median 0.706) was chosen; choosing a different
setting from these results would need new validation.

## Charts considered and not made
- Table S5 (trajectory groups by biome): 9 rows, three columns; the table is already short.
- Supplementary Methods S8 (six combination rules, four measures): a dot plot would help, but the paragraph still holds the
  pre-k25 numbers; bo/agg_check_v3.json has the k25 values. Make it when S8 is updated.
- Effect of k on the interval width and on the share clear of the threshold (S6): a two-line chart would help; numbers are
  pre-k25.
- Stability of thicket expert classes (S2: variability 0.016 / 0.019 / 0.022 / 0.030; pass rates 68 / 44 / 26 / 10%): small,
  keep in the text.
- Spatial correlation of the DoR by distance (S3): a correlogram would show the 3 km argument; needs the rerun's
  79_s3_thicket_deployed output.
