# RECOVER

### Condition and trajectories of South Africa's old fields

[![CI](https://github.com/Geethen/RECOVER/actions/workflows/ci.yml/badge.svg)](https://github.com/Geethen/RECOVER/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Maps: CC BY 4.0](https://img.shields.io/badge/maps-CC%20BY%204.0-lightgrey.svg)](LICENSE-LAYERS)

This repository holds the code, maps and reference results of the article *Decades after abandonment, most of South
Africa's old fields are not near-natural*. Old fields are cropland abandoned before 1990. They are fields on the
1960s 1:50 000 topographic maps that the 1990 South African National Land Cover (SANLC 1990) mapped as natural.
For every 30 m old-field pixel, the code answers two questions:

1. **Stage 1, condition in 2022.** How much more does the pixel resemble untransformed land of its bioregion
   than converted land, adjacent bioregions or invaded land? The answer is the *degree of regeneration* (DoR),
   with a 95% uncertainty interval. The interval and a bioregion threshold put the pixel into one of three
   condition classes: **near-natural**, **indeterminate** or **severely degraded**.
2. **Stage 2, trajectory from 2000 to 2022.** Did gross primary productivity (GPP) and short-vegetation height
   increase, decrease or show no significant trend? The two trends give the pixel's *trajectory group*.

> [!NOTE]
> **Key results, 2022.** The old fields cover 3.8 Mha, and 3.22 Mha of them were not re-converted to cropland,
> built-up land or plantation by 2022. In the 34 assessed bioregions, 58% of this area was severely degraded,
> 22% indeterminate and 20% near-natural. Productivity or height increased on 477 kha outside mapped invasions
> (*positive-trend land*), but 48% of that land was severely degraded.

## What do you want to do?

| I want to … | Go to |
|---|---|
| Look at or analyse the maps of South Africa | [1. Use the maps](#1-use-the-maps) |
| Score sites in my own study area with the same method | [Setup](#setup), then [2. Use the method in your own area](#2-use-the-method-in-your-own-area) |
| Check or rerun the numbers and figures of the article | [Setup](#setup), then [3. Reproduce the article](#3-reproduce-the-article) |
| Understand the method first | [How the method works](#how-the-method-works) |

---

## 1. Use the maps

> [!IMPORTANT]
> **Release status.** The 2022 maps will be archived on Zenodo with a DOI on acceptance of the article. The link
> will be added here. Until then, you can only make the maps yourself, after stages 1–3 of
> [section 3](#3-reproduce-the-article). `pixi run maps` exports existing scores and trends; it does not compute them.
<!-- TODO before submission: add the Zenodo DOI and direct links to the three files. -->

### Files

Three Cloud-Optimised GeoTIFFs (EPSG:4326, about 30 m). The [layer README](results/map_layers/README.md) lists
every band, its scale and no-data value.

| File | Size | What is in it |
|---|---|---|
| `condition_2022.tif` | 403 MB | DoR, the lower and upper bound of its 95% uncertainty interval, the class threshold of the bioregion, and the DoR rescaled to 0–1 for map display |
| `classes_2022.tif` | 51 MB | Condition class (1 near-natural, 2 indeterminate, 3 severely degraded), trajectory group (1–6) and trajectory class (1–7) |
| `trends_2000_2022.tif` | 411 MB | Theil–Sen slopes of GPP and short-vegetation height per year, with their Mann–Kendall p-values |

### What the maps cover

The maps cover the old fields that SANLC 2022 still maps as natural or secondary natural (classes 1–2), that is,
the 3.22 Mha not re-converted. Old-field patches of fewer than 40 connected pixels (3.6 ha, the minimum mapping
unit, MMU) are not in the layer. The condition bands cover the 34 assessed bioregions, which hold more than 99%
of this area. They have no data in the seven bioregions with too few sample points (Table S1 of the article).
The trajectory bands cover all 3.22 Mha.

### Open the maps

- **QGIS or R.** Open the files directly. The values are stored as integers to keep the files small, and each band
  carries its scale factor (for example 0.0001 for DoR). QGIS and R (`terra::rast`) apply the scale for you, so
  do not multiply again.
- **Python.** `rasterio` returns the stored integers. Mask the no-data value, then multiply band *b* by
  `src.scales[b - 1]` (bands count from 1, the list from 0). Or open the file with
  `rioxarray.open_rasterio(path, mask_and_scale=True)`. Check one value: DoR must lie between 0 and 1.
- **Google Earth Engine.** Upload each file as an image asset. In the advanced options, set the pyramiding policy
  to **MODE** for `classes_2022.tif` and **MEAN** for the other two. With the default (MEAN), the class codes are
  averaged in the zoomed-out views. Then set `ROOT` in [`gee_snippet.js`](results/map_layers/gee_snippet.js) to
  your asset folder and paste the script into the Code Editor. It names the bands, applies the scales and shows
  the condition classes. [`gee_load.js`](results/map_layers/gee_load.js) is an explorer app (region summaries,
  pixel time series), built by [`workflow/maps/build_app.py`](workflow/maps/build_app.py).

### Read the values

- **Compare classes, not DoR values, between bioregions.** Each bioregion has its own reference and contrast
  pools and its own class threshold, so neither the raw nor the rescaled DoR is comparable between bioregions.
  The condition class already allows for each bioregion's threshold.
- **The classes.** Near-natural means similar to present untransformed land, which may itself be modified, not
  pristine. Severely degraded does not mean that no regeneration took place, only that the whole interval lies
  below the threshold. Indeterminate is a statement about uncertainty, not an intermediate state of degradation.
- **Positive-trend land** is trajectory groups 1–3. The article also leaves out 5,540 pixels of these groups
  (about 0.5 kha) that lie outside the NIAPS map. "Not invaded" means not on NIAPS-mapped invasions, because NIAPS
  does not map every invasion.
- **Decline** (group 6) marks a statistical decrease of GPP or height, not degradation. Condition is assessed only
  with the condition classes.

---

## How the method works

```mermaid
flowchart LR
    subgraph S1["Stage 1: condition in 2022"]
        A["AlphaEarth embedding<br/>of the pixel, 2022"] --> B["Distances to the 25 nearest points<br/>of each pool, in feature space"]
        R1["Reference pool:<br/>stable untransformed points"] --> B
        R2["Contrast pools:<br/>converted land, adjacent bioregions,<br/>core invaded land"] --> B
        B --> C["DoR (0–1) with a<br/>95% uncertainty interval"]
        C --> D{"Interval vs<br/>class threshold"}
        D -->|above| E["Near-natural"]
        D -->|contains| F["Indeterminate"]
        D -->|below| G["Severely degraded"]
    end
    subgraph S2["Stage 2: trajectory 2000–2022"]
        H["Annual GPP and<br/>short-vegetation height"] --> I["Mann–Kendall test and<br/>Theil–Sen slope"]
        I --> J["Trajectory group<br/>(invaded candidates flagged with NIAPS)"]
    end
```

- **Embeddings.** The AlphaEarth Foundations model summarises one year of satellite data for each pixel as
  64 numbers. Pixels with similar land cover and vegetation structure get similar numbers. For each bioregion, the
  embeddings are whitened (with shrinkage) so that no group of correlated dimensions dominates the cosine distance.
- **Reference pool.** Untransformed points of the bioregion (natural in two land-cover maps, low human
  modification, high biodiversity intactness) that also pass three more rules. Their embeddings are stable from
  2017 to 2025 (stability threshold), they lie more than 2 km from any old field (old-field buffer), and no NIAPS
  pixel in their 3 × 3 window is invaded. The reference is untransformed land with relatively low human
  modification, not pristine vegetation.
- **Contrast pools.** These represent ways in which an old field can fail to regenerate. Converted land (cropland
  and built-up land) is the former land use. Untransformed points of adjacent bioregions test whether a field
  resembles its own bioregion more than its neighbours. Core invaded points (all nine NIAPS pixels of the 3 × 3
  window invaded) are used in the 22 of 34 bioregions that have enough of them.
- **Score.** Reference and contrast points within 3 km of the pixel are ignored (the 3 km exclusion zone). For
  each pool, the DoR compares the mean cosine distance to the 25 nearest reference points with that to the 25
  nearest points of the pool. A power mean (p = −10) combines the pool DoRs. It stays close to the lowest of them,
  so a pixel scores high only if it differs from every contrast pool.
- **Class.** A bootstrap resamples the reference pool and each contrast pool 200 times, for up to 16 random pixels
  in each 1 km cell. The 2.5th and 97.5th percentiles of the differences between the resampled and the original
  DoR, pooled over these pixels, give two offsets. They form the approximate 95% uncertainty interval of every
  pixel in the cell. The interval includes only the sampling variability of the pools.
  The class threshold of each bioregion is the DoR that best separates its reference points from its converted
  points (maximum Youden's J). The class depends on where the interval lies relative to this threshold.
- **Trajectory.** For GPP and short-vegetation height, a Mann–Kendall test (α = 0.05) and a Theil–Sen slope give
  increase, decrease or no significant trend. The trajectory groups are 1 GPP and height increased, 2 only GPP
  increased, 3 only height increased, 5 no significant trend and 6 decline. A pixel declines when either variable
  decreases, even if the other increased. Groups 1–3 are regeneration candidates. Candidates on NIAPS-mapped
  invasions form group 4, the invaded candidates, and the rest are positive-trend land.

<details>
<summary><b>Figure: how the reference and contrast points are chosen</b> (Fig. S3 of the article)</summary>
<p align="center">
  <a href="docs/figures/method_reference_selection.png"><img src="docs/figures/method_reference_selection.png" width="900"
       alt="Reference selection and scoring: (a) the rules that build the reference and contrast pools for each bioregion, (b) the steps for each old-field pixel, (c) a plan view of the spatial rules."></a>
</p>
<p align="center"><sub><b>a</b>, untransformed points become reference points only if they are stable, more than 2 km
from old fields and not on NIAPS-mapped invasions; the three contrast pools are converted land, adjacent bioregions
and core invaded land. <b>b</b>, steps for each old-field pixel: the 25 nearest points of each pool in feature space
(the embeddings), not the 25 nearest in geographic space. <b>c</b>, plan view of the spatial rules: the 3 km exclusion
zone and the local buffer (from 8 km, widened where needed), which is used only in a sensitivity analysis. Click the figure for full size.</sub></p>
</details>

The article gives the full method and the reasons for each setting.

---

## Setup

You need [git](https://git-scm.com/) and [pixi](https://pixi.sh). pixi installs Python, GDAL and every other
package at the exact versions used for the article, on Windows, Linux or macOS.

```bash
git clone --recurse-submodules https://github.com/Geethen/RECOVER.git
cd RECOVER
pixi install --locked     # the exact package set of the article runs
pixi run test             # quick check, no network needed
```

The repository has two environments: `default` for the analysis and `gee` for the Earth Engine steps
(`pixi run -e gee ...`). Run Python from the repository root with `pixi run python`.

<details>
<summary><b>Earth Engine and Rust set-up</b> (for the data-extraction steps, and for faster stages 2 and 4)</summary>

- **Earth Engine.** Authenticate once with `pixi run -e gee earthengine authenticate`. Set `EE_PROJECT` to your
  Earth Engine project: copy `.env.example` to `.env`, fill it in and export it (bash: `set -a; source .env; set +a`;
  PowerShell: `$env:EE_PROJECT = "your-project"`), because pixi does not read `.env` files. Never commit `.env`.
  The extraction scripts read input assets under `projects/ee-gsingh/assets/RECOVER/`: the old-field layer
  (`abandoned_ag`), the seven-class reclassification of SANLC 2022 (`sanlc2022_7class`), NIAPS and the bioregions.
  To use your own copies, change the asset paths.
- **Rust kernels (optional).** Stage 2 runs on Linux, macOS and Windows. On Windows,
  `workflow/scoring/score_oldfields.py` can use faster Rust kernels: `cd condition/rust_kernels && pixi run build`
  copies `condition_rs.dll` next to its Python wrapper. Without the DLL, or with `DOR_RUST=0`, the script uses its
  numpy/numba path, which gives the same results (the kernel tests check this) but runs more slowly.
- **knndm Rust kernels (strongly recommended for stage 4).** The spatial cross-validation folds come from
  [pyKNNDM](https://github.com/Geethen/pyKNNDM). Without its Rust kernels, pyKNNDM uses a pure-Python k-means, which
  gives bit-identical folds but takes hours for each large bioregion (Bushmanland: 29 s with the kernels, more
  than 6 h without). On Windows, `cd condition/rust_kernels && pixi run build-knndm` (needs git and access to
  GitHub) builds them at the commit pinned in `pixi.toml`, and the root environment loads them through
  `KNNDM_RS_LIB`. On Linux or macOS, install Rust, run `cargo build --release` in a checkout of pyKNNDM at the
  pinned commit and set `KNNDM_RS_LIB` to `target/release/libknndm_rs.so` (`.dylib` on macOS). A library built
  from another commit can fail to load. The fold builder warns when it runs without the kernels.

</details>

---

## 2. Use the method in your own area

This section scores your own sites with the core of the method: one reference pool and one contrast pool
(converted land). It does not reproduce the full South African workflow (see the end of this section).

You need three sets of points for one region and one year:

| Points | `role` | Example |
|---|---|---|
| **Sites** you want to score | `site` | old fields, restoration sites, rangeland plots |
| **Reference points**: untransformed land | `reference` | protected areas, intact vegetation that stayed stable over several years |
| **Contrast points**: converted land | `converted` | active cropland, built-up land |

Use at least a few hundred reference and contrast points, from the same ecosystem type or bioregion as your sites.

### Step 1. Get the embeddings (Google Earth Engine)

The AlphaEarth embeddings are free in Earth Engine. Upload your points as one table asset with a `role` column
(values as in the table above). Then run this script with `pixi run -e gee python`. It adds the 64 embedding values
(bands `A00`–`A63`) to each point:

```python
import ee

ee.Initialize(project="your-ee-project")
points = ee.FeatureCollection("projects/your-ee-project/assets/my_points")

embeddings = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
              .filterDate("2022-01-01", "2023-01-01")
              .mosaic())
table = embeddings.sampleRegions(collection=points, scale=10, geometries=False)
ee.batch.Export.table.toDrive(table, description="embeddings_2022", fileFormat="CSV").start()
```

The export runs on Google's servers. Follow it in the Tasks tab of the Code Editor, then download
`embeddings_2022.csv` from your Google Drive.

### Step 2. Score your sites (Python)

Run this with `pixi run python` from the repository root:

```python
import numpy as np
import pandas as pd
from condition.whiten import fit_whitener
from condition.core import cosine_dists_to_set, knn_score, bootstrap_ci, classify

bands = [f"A{i:02d}" for i in range(64)]
df = pd.read_csv("embeddings_2022.csv").dropna(subset=bands)
X_reference = df.loc[df["role"] == "reference", bands].to_numpy()
X_converted = df.loc[df["role"] == "converted", bands].to_numpy()
X_sites = df.loc[df["role"] == "site", bands].to_numpy()

# Whitening with shrinkage, as in the article (unit length, whiten, unit length again)
whiten = fit_whitener(np.vstack([X_reference, X_sites]), shrink=0.625)
G, B, S = whiten(X_reference), whiten(X_converted), whiten(X_sites)

k = 25            # number of nearest points of each pool
threshold = 0.5   # placeholder only: fit your own class threshold (see the tip below)
rng = np.random.default_rng(0)

for site in S:
    d_reference = cosine_dists_to_set(site, G)
    d_converted = cosine_dists_to_set(site, B)
    dor, lo, hi = bootstrap_ci(lambda g, b: knn_score(g, b, k),
                               d_reference, d_converted, n_boot=200, rng=rng)
    print(f"DoR {dor:.2f} (95% uncertainty interval {lo:.2f}-{hi:.2f}): {classify(dor, lo, hi, threshold)}")
```

The bootstrap here resamples the reference and contrast points for each site. The article's maps use the faster
approximation per 1 km cell described in [How the method works](#how-the-method-works).

`classify` returns code names. This table maps them to the article's classes:

| Class in the article and maps | Map code | Returned by `condition.core.classify` | Written by the scoring scripts |
|---|---|---|---|
| Near-natural (interval above the threshold) | 1 | `regenerating` | `good` |
| Indeterminate (interval contains the threshold) | 2 | `indistinguishable` | `indistinguishable` |
| Severely degraded (interval below the threshold) | 3 | `degraded` | `poor` |
| No score (missing or non-finite input) | no data (0) | `no_data` | – |

> [!TIP]
> **Choosing the class threshold.** A DoR of 0.5 means that a site is equally far from the reference and the
> contrast points, but 0.5 is not the class threshold. In the article, the class threshold of each bioregion is the
> DoR that best separates its reference points from its converted points (maximum Youden's J); the full workflow
> ignores points within 3 km, so a point is never compared with itself. The example above has no such exclusion
> zone. To fit your threshold, keep a random subset of your reference and converted points out of the pools, score
> them, and choose the DoR with the largest Youden's J:
>
> ```python
> from sklearn.metrics import roc_curve
> # dor_held: DoR of the held-out points; is_reference: 1 for reference, 0 for converted
> fpr, tpr, thr = roc_curve(is_reference, dor_held)
> threshold = thr[np.argmax(tpr - fpr)]
> ```

The full South African version in [`workflow/common/scorer.py`](workflow/common/scorer.py) adds the following:

- The 3 km exclusion zone: reference and contrast points within 3 km of the scored pixel are ignored.
- Two more contrast pools: untransformed points of adjacent bioregions, and core invaded points. A power mean
  (p = −10) combines the pool DoRs.
- The reference-point rules (Table 1 of the article), including the stability threshold, the 2 km old-field buffer
  and the NIAPS rule.

The article's trend step is
[`workflow/trends/trends_mann_kendall.py`](workflow/trends/trends_mann_kendall.py): Mann–Kendall test
(α = 0.05) and Theil–Sen slope per pixel, giving seven trajectory classes. The article's six trajectory groups
combine these classes with the NIAPS flag. The functions `mk_sen` and `classify` work on any array with one row of
annual values per pixel. [`trends_hamed_rao.py`](workflow/trends/trends_hamed_rao.py) repeats the test with a
correction for serial autocorrelation (Hamed–Rao), as a sensitivity analysis.

The package itself is described in [`condition/README.md`](condition/README.md).

---

## 3. Reproduce the article

### What you can reproduce

| Part | From what |
|---|---|
| Stages 2–7 (scores, trends, evaluation, numbers, figures, maps) | the derived input tables in `data/` (to be archived with a DOI on acceptance; see [Input data](#input-data)) |
| Stage 1 (inputs) | public datasets and the article's Earth Engine assets (see [Earth Engine set-up](#setup)) |
| Expert-point evaluation (`evaluate-expert`, Fig. 7b, Fig. S4) | the expert thicket labels (Van der Merwe et al., in prep.), whose access terms are still being confirmed; they are not in this repository |

The committed files in `results/` and `results/tuning/nested_v3/` are the reference values: compare your rerun with
them (`git diff results/` shows every change). See also [Known gaps](#known-gaps).

### Run the stages

Run from the repository root, one stage at a time and in the order of the table: each stage reads the outputs
of the stages before it. The sensitivity summary of stage 5 needs up to about 30 GB of memory, so use a machine
with 32 GB of RAM and do not run two stages at once.
On a 14-core laptop, stage 2 took about 3.5 h (with the stage-2 Rust kernels) plus 2.5 h for the sensitivity runs,
stage 3 about 5 min, stage 4 under 1 h (with the knndm kernels) and stage 5 about 2 h.
[`workflow/README.md`](workflow/README.md) lists every script.

| Stage | Command | Output |
|---|---|---|
| 1. Inputs | scripts in `workflow/inputs/` (see [Input data](#input-data); needs network, Earth Engine and Source Cooperative) | embeddings, sample points, trend inputs |
| 2. Scores | `pixi run scores`, then `pixi run scores-sensitivity` (three sensitivity runs that stage 5 reads); for the remaining rows of Fig. S9, see [Settings that select variants](workflow/README.md#settings-that-select-variants) | DoR, 95% uncertainty interval and class for every old-field pixel and sample point, 2022 |
| 3. Trends | `pixi run trends` | Mann–Kendall GPP and height trends, and the Hamed–Rao version that later stages also read |
| 4. Evaluation | `pixi run evaluate`, and `pixi run evaluate-expert` if you have the expert points | spatial cross-validation per bioregion, nested cross-validation, agreement with the expert labels |
| 5. Numbers | `pixi run numbers` | `results/headline_numbers.json` and the other summaries, supplementary tables |
| 6. Figures | `pixi run -e gee python workflow/figures/example_imagery.py`, then `pixi run figures` | `results/figures/`; numbered as in the article (Fig1 … FigS12) in `results/figures/article/` |
| 7. Maps | `pixi run maps` | `results/map_layers/` |

### Settings

The settings are `CONFIGS["v3_k25"]` in [`workflow/common/scorer.py`](workflow/common/scorer.py) (Table S2 of the
article):

| Setting | Value |
|---|---|
| Nearest points of each pool (k) | 25 |
| Neighbours chosen in | feature space (neighbour parameter s = 1), not geographic space |
| Whitening shrinkage | 0.625 |
| Stability threshold | 5th percentile of the inter-annual variability of cropland in the bioregion |
| Old-field buffer | 2 km |
| Combination of the contrast-pool DoRs | power mean, p = −10 |
| Adjacent-bioregion points | at least 28.5 km from the shared boundary (at most 2,000 points) |
| Minimum pool size (fixed, not tuned) | max(35, k) points in every reference and contrast pool |
| Exclusion zone (fixed, not tuned) | 3 km |

The article tuned seven parameters with nested spatial cross-validation and multi-objective Bayesian optimisation
([`workflow/tuning/nested_search.py`](workflow/tuning/nested_search.py), separate environment in
`workflow/tuning/optenv/`). The nested cross-validation estimates how well the whole tuning procedure works. For
the maps, the selection rule was applied to all data. It ranked a combination with k = 47 first; the article uses
the fourth-ranked combination (k = 25), because it keeps the core invaded pool in 18 of the 30 tested bioregions,
against 16 at k = 47. The trial logs are committed, so you do not need to rerun the tuning.

### Input data

Large inputs are not in git. The scripts expect them in `data/` ([`workflow/common/paths.py`](workflow/common/paths.py)).
The derived tables will be archived with a DOI on acceptance.
<!-- TODO before submission: add the Zenodo DOI of the derived input tables. -->

| Input | Path | Made by (`workflow/inputs/`) |
|---|---|---|
| GPP and short-vegetation height 2000–2022 per old-field pixel | `data/external/abandoned_ag_gpp_2000_2022_SA_filled.parquet` | `gpp_height_series.py`, then `oldfield_refill_*.py` |
| Bioregions, NIAPS and the 30 m grid (rasters) | `data/external/bioregions_30m.tif`, `niaps_binary_30m.tif`, `trajectory_classification_30m.tif` | national datasets; `trajectory_raster.py` |
| AlphaEarth annual embeddings 2017–2025 at every old-field pixel and at the national sample | `data/extracted/aef/` | `oldfield_points.py`, `oldfield_embeddings.py`, `sample_points.py`, `sample_round_*.py` |
| National sample with point roles and the untransformed-point criteria | `data/points/national_points_v3.parquet` | `sample_table.py`, `sample_table_merge_rounds.py`, `natural_criteria_*.py` |
| Embeddings of 2022 and 2025 | `data/points/emb_2022.parquet`, `emb_2025.parquet` | `embeddings_by_year.py` |
| NIAPS flags, old-field distances, the national sample with the field plots | `data/points/niaps.parquet`, `niaps_national_v3.parquet`, `old_field_dist_v3.parquet`, `old_field_dist_points.parquet`, `points.parquet` | `niaps_*_points.py`, `oldfield_distance.py` |
| Covariates (CHELSA climate, GEM-15 slope, MODIS fire, natural land nearby) | `data/points/driver_covariates.parquet` | `driver_covariates.py`, `driver_covariates_chelsa_gem.py` |
| Expert thicket-condition points (test set) | `data/extracted/aef/thicket/`, `data/points/test_points.parquet` | supplied by the data owners; access terms to be confirmed |

Bioregion names are in `data/bioregion_names.csv` (in git). The source datasets are the AlphaEarth Foundations
embeddings (Source Cooperative and Earth Engine); the 1960s 1:50 000 topographic maps and SANLC 1990 (old-field
layer); SANLC 2022; the SBTN Natural Lands map, the natural-forest probability map, the global Human Modification
map (2022) and the Biodiversity Intactness Index (untransformed-point criteria); NIAPS; the bioregions of the
national vegetation map (Mucina and Rutherford, 2006); Global Pasture Watch GPP and short-vegetation height
(ggpp-30m v1, gsvh-30m v1); CHELSA V2.1; GEM-15; and MODIS burned area.

### Known gaps

<details>
<summary><b>Show the known gaps</b></summary>

- `pixi run evaluate` writes `results/crossval_bioregions_v3_oofw_reference_unoptimised.*`. Table S1 uses its
  old-field sample-point counts to mark the bioregions reported with a caveat. The `_caveat4` variant (Drakensberg
  Grassland and Mesic Highveld Grassland) came from a separate run whose settings were not recorded; the committed
  JSON is the reference.
- Three inputs come from the project's earlier extraction runs, and no script here writes them: the point lists
  `data/extracted/aef/{sample,thicket}/meta.parquet`, the expert-point table `expert_points_scored.csv`, and the
  per-ecoregion `data/external/recovery_scores_eco*.parquet` that `bioregion_ids.py` and `niaps_filter.py` read.
  They will be archived with the derived inputs.
- `workflow/figures/example_imagery.py` (Fig. 6) asks the Esri Wayback metadata service about each of about 200
  imagery releases per site. The service sometimes stops answering, and then the script waits for a long time. When
  that happens, stop it and run it again later. It saves the answers in `workflow/figures/wayback_cache.json`,
  which git ignores.
- Stage 2 also scores 2025, because `workflow/numbers/headline_numbers.py` reads both years. The article and the
  maps report 2022 only.
- Without the expert points, `evaluate-expert` cannot run, the expert panel of the validation figure (Fig. 7b)
  stays empty and Fig. S4 is not drawn; their committed references are `results/expert_years.json` and
  `results/expert_decomp/summary.txt`. The expert-correlation figure (Fig. S6) is rebuilt from the committed log
  `results/tuning/nested_v3/expert_corr.jsonl`.
- Table S1 and Fig. 7a read the committed `results/crossval_bioregions_v3_oofw_*.json` and
  `results/tuning/nested_v3/fig5a_nested_outer.json`, so they run without a rerun of stage 4.
- Fig. S5 is a drawn diagram (`docs/figures/figS5_nested_cv.png`), not made by a script.

</details>

### Repository layout

<details>
<summary><b>Show the repository layout</b></summary>

```text
pixi.toml, pixi.lock     # locked conda-forge environments: default and gee (Python 3.12, GDAL, NumPy, scikit-learn, ...)
condition/               # the `condition` package: whitening, DoR, spatial folds, Rust kernels; unit tests
aef_loader_plus/         # git submodule: AlphaEarth embedding reader (Source Cooperative COGs)
workflow/                # the article's workflow, one folder per stage (index: workflow/README.md)
├── common/              # shared modules: paths, the scorer and its settings, contrast pools
├── inputs/              # build the inputs (Earth Engine, AlphaEarth)
├── scoring/  trends/  evaluation/  tuning/
└── numbers/  sensitivity/  figures/  maps/
data/                    # inputs (not in git, except bioregion_names.csv)
results/                 # reference results the article's numbers come from; figures/, map_layers/, tuning/
docs/                    # README figure, Fig. S5, extraction notes
```

The `research` branch holds the full research history (exploratory analyses, superseded settings and the earlier
RECOVER work). You do not need it to use or reproduce anything here.

</details>

### For developers

<details>
<summary><b>Show the developer notes</b></summary>

- Hooks: [prek](https://prek.j178.dev/) (`uv tool install prek`, then `prek install`; `prek run --all-files`).
  The configuration is in `prek.toml`.
- Lint: `pixi run lint` (ruff, package code). CI (`.github/workflows/ci.yml`) runs prek and the unit tests.
- The repository follows the [NINA Python template](https://github.com/NINAnor/template-python): ruff, prek
  hooks, editorconfig, actions pinned by commit, and secrets kept out of git (`.env`). It uses pixi in place of
  uv because the geospatial stack needs conda-forge GDAL.

</details>

---

## Licence and citation

- **Code:** [MIT](LICENSE).
- **Maps** (`results/map_layers/*.tif`) and other derived data: [CC BY 4.0](LICENSE-LAYERS). Credit the
  authors and cite the article when you use them.
- **Input datasets** keep their own licences (see [Input data](#input-data)).

To cite this work, see [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button). The article
reference will be added on publication.
