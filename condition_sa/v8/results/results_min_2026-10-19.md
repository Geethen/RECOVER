# Results under the min aggregation (2026-10-19): proposed text for the manuscript draft

Source files: results/paper_matrix.json, paper_robustness.json, paper_transitions.json, paper_checks.json,
paper_population*.csv, deploy_all_bioregions_v3_oofw_reference_unoptimised.parquet, expert_years.json,
national/data/aef/thicket/rank_rf_vs_v8.json; derived numbers in the scratchpad results_numbers.json
(same population as 42_: reported bioregions, SANLC 2022 class 1-2, with a trajectory).
Mean-era inputs are archived in results/_mean_2026-10-19/.
Sections 3.1 and 3.2 also change because the seven failed tiles were re-extracted; they do not depend on the score.

## Headline numbers, old (mean, before re-extraction) -> new (min)

| Quantity | Old | New |
|---|---|---|
| Improving land (uninvaded, GPP and/or height up) | 215 kha | 216 kha |
| Improving land: severely degraded / indist. / good | 62 / 20 / 18 % | 48 / 26 / 26 % |
| All scored land 2022: severely degraded / indist. / good | 68 / 16 / 16 % | 56.6 / 20.7 / 22.7 % |
| Height only: severely degraded / good | 70 / 14 % | 53 / 21 % |
| GPP only: severely degraded / good | 56 / 23 % | 48 / 29 % |
| Invaded candidates: severely degraded / good | 62 / 14 % | 39 / 26 % |
| Good share: no trend / declining / improving | 15 / 16 / 18 % | 22 / 21 / 26 % |
| All-natural reference, improving: sev. / indist. / good | 35 / 32 / 33 % | 24 / 29 / 47 % |
| All-natural reference, good: no trend vs improving | 41 vs 33 % | 48 vs 47 % |
| Out-of-fold thresholds, improving severely degraded | 58-67 % | 44-52 % |
| Threshold +-0.01, improving severely degraded | 53-69 % | 41-55 % |
| Median natural-vs-cropland AUC (26 reported bioregions; the draft's 0.964 also counted the thicket expert-block run) | 0.966 (draft: 0.964) | 0.972 |
| Lowest AUC | IOCB 0.84, Alluvial 0.84 | IOCB 0.87; Namaqualand Sandveld and Trans-Escarpment Succulent Karoo 0.88 |
| Thicket ranking M (SBAPP sample), 2022 / 2025 | 0.71 / 0.69 | 0.72 / 0.70 |
| Expert test J, 2022 / 2025 | 0.715 / 0.688 | 0.733 / 0.714 |

The story changes in one place. Under min, close to half (48%) of improving land is severely degraded, not two thirds,
and invaded candidates are no longer less often good than uninvaded ones (26% vs 26%). Trajectory still separates
condition only weakly (21-26% good across groups).

## 3 Results

Unless stated otherwise, numbers refer to 2022, the stable natural/semi-natural references and the 26 reported bioregions.

### 3.1 Extent and coverage

The 1960s maps record 3.2 Mha of cropland that was natural in 1990. Of this, 2.74 Mha is still natural or secondary
natural in 2022 (Fig. 1b). Grassland (1.30 Mha) and Savanna (0.89 Mha) hold 80% of it.

The reported bioregions cover 1.41 Mha, 51% of the still-natural land. Coverage is complete in Albany Thicket, the
Indian Ocean Coastal Belt and the Succulent Karoo; 88% in Fynbos; 73% in Savanna; and 21% in Grassland (Table S1).
The missing Grassland lies mostly in the Mesic Highveld (518 kha) and Sub-Escarpment Grassland (483 kha) bioregions.
Both have scores but fail the evaluation checks.

Fig. 1b caption: delete "square gaps are seven failed 50 km extraction tiles, now being re-extracted".

### 3.2 Productivity and height trajectories, 2000-2022

Most old fields showed no significant trend in either GPP or vegetation height (67% of scored area; Fig. 2). A
further 15% declined in at least one. Another 15% rose without a NIAPS flag: GPP and height together on 5.3%, GPP
alone on 4.8% and height alone on 5.2%. Their combined area of 216 kha is what we call improving land. Under the
autocorrelation-corrected test it falls to 206 kha, and with false-discovery-rate control to 110 kha (Table S2).

Second paragraph: unchanged (IOCB 49%, Albany Thicket 34%, Fynbos 26%, Grassland 7%, Nama-Karoo 6%; Fynbos decline
25%; 14% of candidates on NIAPS invasions; IOCB 49%, Albany Thicket and Nama-Karoo 17-18%; 21% vs 10%).

### 3.3 Condition in 2022 and 2025

Against stable natural/semi-natural references, 56.6% of scored old-field area was severely degraded, 20.7%
indistinguishable and 22.7% good in 2022. The shares in 2025 were within 1.1 percentage points (Fig. 3). Among
biomes with at least 10 kha scored, the good share was largest in Fynbos (39%) and the Nama-Karoo (34%), and
smallest in Azonal vegetation (11%), Albany Thicket (15%) and Savanna (17%). It was 21-27% in Grassland, the
Succulent Karoo and the Indian Ocean Coastal Belt. (Forest, 6.9 kha scored, was 77% good.)

### 3.4 Improving but often still severely degraded

Close to half of improving land was severely degraded (Fig. 4a). Of the 216 kha whose GPP and/or height rose
without a NIAPS flag, 48% was severely degraded, 26% indistinguishable and 26% good. Single-variable gains differed.
Where only height rose, 53% was severely degraded and 21% good. Where only GPP rose, the figures were 48% and 29%.
Invaded candidates were less often severely degraded (39%) and as often good (26%); the difference sits in the
indistinguishable class (35% against 26%), not in the good class.

Trajectory did little to separate condition. Land with no trend was good on 22% of its area and declining land on
21%, against 26% for improving land.

The headline depends on what counts as the reference. Against all natural/semi-natural points rather than the
stable ones, the same improving land splits 24% severely degraded, 29% indistinguishable and 47% good (Fig. 4b).
Under this reference, land with no trend is good as often as improving land (48% vs 47%).

The headline is robust to the trend test: 48% severely degraded and 26% good under the autocorrelation-corrected
test, and 44% and 27% with false-discovery-rate control. It is sensitive to the threshold. The five out-of-fold
thresholds give 44-52% severely degraded, and shifting the threshold by +-0.01 raw score units gives 41-55% (Table S3).

Two checks bear on reference scope and invasion:

- Local vs bioregion references. On the 96 kha of improving land that has both scores, the two give the same
  answer: 37% severely degraded and 36% good under each (Fig. S6). This land is in better condition than improving
  land as a whole, so the earlier gap between scopes reflected which land has local references, not the scope itself.
- The NIAPS term. Removing it from the score (and refitting the thresholds) raises the good share of invaded
  candidates from 26% to 31%; the good share of uninvaded improving land stays at 26% (Fig. S3). Under the minimum
  the NIAPS term can only lower a raw score, so this compares class shares after recalibration, not raw scores.

In the eight scored but unreported bioregions, improving land (202 kha) was in worse condition: 53% severely
degraded and 18% good against stable references; 31% and 33% against all natural/semi-natural references (Fig. S7).

### 3.5 Persistence from 2022 to 2025

Condition classes were persistent over three years, and more so when severely degraded (Fig. 4c). Of improving land
that was severely degraded in 2022, 82% was still severely degraded in 2025, and 3% had become good. Of improving
land that was good in 2022, 72% stayed good and 7% became severely degraded.

Natural/semi-natural points outside the stable reference pool, matched on bioregion and distance from the threshold,
kept their class less often when
severely degraded (73%) and more often when good (81%). Good old fields were therefore less stable than comparable
natural/semi-natural land, by 9 percentage points. Without matching the gap was 11 points (83% for
natural/semi-natural land).

### 3.6 Performance of the condition score

The score separated natural/semi-natural land from cropland out of fold in every reported bioregion (Fig. 5a). The
median weighted AUC over the 26 bioregions was 0.972, and the lowest values were in the Indian Ocean Coastal Belt
(0.87), the Namaqualand Sandveld (0.88) and the Trans-Escarpment Succulent Karoo (0.88). A simpler score separated them better (median 0.984): all natural/semi-natural points
as the good pool and converted land as the only bad pool. That is the cost of the stricter references and the
extra bad pools.

On expert-labelled Albany Thicket points, scores fell in the expected order: intact > moderate > severe >
transformed (Fig. 5b). On these independent expert test points, M was 0.73 in 2022 and 0.71 in 2025 (the HCAS-style
score on the same embeddings and points: 0.51, 2025). On the SBAPP expert reference sample, M was 0.72 in 2022 and
0.70 in 2025, against 0.84 for the supervised SBAPP random forest on its own sample (Fig. 5c). M is the mean of the
three class-pair AUCs over the three thicket types (figures label it J; it is not Youden's J).

Thresholds fitted out of fold reproduced the in-sample class rates: 92.2% vs 91.9% of stable natural/semi-natural
points classed good, and 93.9% vs 94.3% of cropland classed severely degraded.

## Also to change outside Results

- Highlights 2-3: "Of 216 kha with rising GPP or height, 48% remained severely degraded in 2022"; "Only 26% of
  improving old fields resembled stable natural/semi-natural references". Highlight 4 (65-78% vs 91%) needs the
  persistence numbers: good old fields 72% vs 83% for natural/semi-natural land (81% when matched).
- Abstract "Key numbers" bullet and the two framing paragraphs (62% / 18%, invaded 62% / 14%).
- Methods 2.5: say that the three distance ratios are combined by their minimum, so a pixel is only as good as its
  closest failure mode. The minimum was chosen over the arithmetic, geometric and harmonic means and the Zimmermann
  gamma operator by a rule stated before the cross-validated comparison: highest training-plot J, provided national
  separability is not worse on balance (median AUC difference >= 0, Wilcoxon not significant for "worse"). Be candid:
  an earlier exploratory run (54_) had looked at the expert test points; the minimum passed the rule but was
  significantly worse than the mean in 9 of 26 bioregions and better in 10 (harmonic mean: 2 worse, 12 better).
  Details in a new supplementary section (results/aggregation_cv.json).
- Discussion caveat: in intact thicket the lowest ratio is most often the invasion term (45-55% of intact expert
  points, depending on year and point set; results/expert_years_scores.parquet), so dense woody old fields are
  judged by how close they are to invaded stands.
- Fig. 4c and Fig. S2: the dashed natural-land lines now use naturals outside the stable pool (83% good / 75%
  severely degraded kept), the same population as the persistence text; before they included the stable pool (89%).
- Working notes 3.4-3.8 tables and the Figure plan text carry the old numbers (62/18, 0.964, J 0.71/0.68).
- Re-upload the regenerated figures (v8/figures/paper: fig1_extent, fig2_trajectory, fig3_condition_2022,
  fig4_matrix_2022, fig5_validation and the supplementary figures).
