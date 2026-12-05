# RECOVER

### How well is abandoned cropland in South Africa regenerating?

[![CI](https://github.com/Geethen/RECOVER/actions/workflows/ci.yml/badge.svg)](https://github.com/Geethen/RECOVER/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Maps: CC BY 4.0](https://img.shields.io/badge/maps-CC%20BY%204.0-lightgrey.svg)](LICENSE-LAYERS)

This repository holds the code, maps and reference results for our article on the condition of abandoned cropland
in South Africa. For every abandoned 30 m pixel, the code asks two questions:

1. **Where is the land now?** How similar is it to nearby near-natural land, and how similar is it to cropland and
   other transformed land? The answer is a score from 0 to 1, the *degree of regeneration* (DoR), with a 95%
   interval.
2. **Which way is it moving?** Did vegetation productivity (GPP) and vegetation height go up, stay level or go down
   from 2000 to 2022?

---

## What do you want to do?

| I want to … | Go to |
|---|---|
| Look at or analyse the maps for South Africa | [1. Use the maps](#1-use-the-maps) |
| Score sites in my own study area with the same method | [2. Use the method in your own area](#2-use-the-method-in-your-own-area) |
| Check or rerun the numbers and figures in the article | [3. Reproduce the article](#3-reproduce-the-article) |

---

## How the method works

```mermaid
flowchart LR
    A["Satellite embeddings<br/>(AlphaEarth, 64 values per pixel per year)"] --> B["Compare each abandoned pixel<br/>with reference land in its bioregion"]
    R1["Stable untransformed reference land"] --> B
    R2["Three contrast pools:<br/>converted land (cropland, built-up),<br/>adjacent bioregions, invaded land"] --> B
    B --> C["Degree of regeneration (0–1)<br/>with a 95% interval"]
    C --> D{"Interval vs<br/>bioregion threshold"}
    D -->|above| E["Near-natural"]
    D -->|contains| F["Indeterminate"]
    D -->|below| G["Severely degraded"]
```

- **Embeddings.** Google's AlphaEarth Foundations model summarises one year of satellite data for each pixel as
  64 numbers. Pixels with similar land cover and vegetation structure get similar numbers.
- **Reference land.** For each bioregion we take untransformed (natural) points that stayed stable from 2017 to 2025 and lie
  away from old fields. Points with invasive alien plants are never used as references.
- **Contrast pools.** Three sets of points show what the land should *not* look like: converted land (cropland and
  built-up), near-natural land of adjacent bioregions, and land with invasive alien plants.
- **Score.** For each abandoned pixel we find the 25 most similar near-natural points and the 25 most similar
  points of each contrast pool. Each pool gives one DoR: near 1 if the pixel is closer to the near-natural
  points, near 0 if it is closer to the contrast points. The three DoRs are combined with a power mean that sits
  close to the lowest of the three, so a pixel scores high only if it differs from all three pools.
- **Class.** We resample the reference points to get a 95% interval for each DoR. The class depends on where this
  interval lies relative to a threshold for the bioregion. Because the interval is used, a pixel gets a definite
  class only when the evidence is clear.
- **Trend.** A Mann-Kendall test (p < 0.05) and a Theil-Sen slope on the annual GPP and vegetation-height series
  give the direction of change from 2000 to 2022. A decrease in either series overrides an increase in the other.
  *Positive-trend land* is land where at least one of the two increases, neither decreases, and the NIAPS map
  shows no invasive alien plants (pixels outside the NIAPS map are left out).

| Class in the article and maps | Map code | Returned by `condition.core.classify` | Written by the scoring scripts |
|---|---|---|---|
| Near-natural (interval above the threshold) | 1 | `regenerating` | `good` |
| Indeterminate (interval contains the threshold) | 2 | `indistinguishable` | `indistinguishable` |
| Severely degraded (interval below the threshold) | 3 | `degraded` | `poor` |

<p align="center">
  <img src="docs/figures/method_reference_selection.png" width="900"
       alt="Reference selection and scoring: (a) the rules that build the reference and contrast pools for each bioregion, (b) the steps for each old-field pixel, (c) a plan view of the spatial rules.">
</p>
<p align="center"><sub><b>How the reference points are chosen and each pixel is scored</b> (Fig. S3 of the article).
<b>a</b>, untransformed points become references only if they are stable, more than 2 km from old fields and free of
invasive alien plants; the three contrast pools are converted land, adjacent bioregions and invaded land.
<b>b</b>, steps for each old-field pixel. <b>c</b>, plan view of the spatial rules.</sub></p>

The article gives the full method and the reasons for each setting.

---

## 1. Use the maps

The 2022 maps are three Cloud-Optimised GeoTIFFs (EPSG:4326, about 30 m). They cover the abandoned cropland in
the article's study domain.

| File | What is in it |
|---|---|
| `condition_2022.tif` | DoR, the lower and upper bound of its 95% interval, the bioregion threshold, a 0–1 condition index |
| `classes_2022.tif` | Condition class (1 near-natural, 2 indeterminate, 3 severely degraded), trend group, trend class |
| `trends_2000_2022.tif` | GPP and vegetation-height slopes per year, with their Mann-Kendall p-values |

<!-- TODO before submission: add the Zenodo DOI of the final layers here. -->
**Get the files:** download them from Zenodo (DOI added on publication), or make them yourself with
`pixi run maps` (see [section 3](#3-reproduce-the-article)).

**Open them in QGIS, R or Python:** the files are standard GeoTIFFs. Values are stored as integers to keep the
files small, and each band carries its scale factor (for example 0.0001 for DoR) in the file. QGIS and R
(`terra::rast`) apply the scale for you, so do not multiply again. In Python, `rasterio` returns the stored
integers: mask the no-data value, then multiply by `src.scales[i]`, or open the file with
`rioxarray.open_rasterio(path, mask_and_scale=True)`. Check one value: DoR must lie between 0 and 1.

**Open them in Google Earth Engine:** upload each file as an image asset, then paste
[`gee_snippet.js`](results/map_layers/gee_snippet.js) into the Code Editor. It names the bands, applies
the scales and shows the condition classes. [`gee_load.js`](results/map_layers/gee_load.js) is an
explorer app (region summaries, pixel time series) built by `workflow/maps/build_app.py`.

The [layer README](results/map_layers/README.md) lists every band, its scale and no-data value,
and the upload settings.

> [!NOTE]
> DoR compares a pixel with reference land **in the same bioregion**. Compare DoR values within a bioregion. To
> compare across bioregions, use the condition class, which already allows for each bioregion's own threshold.

---

## 2. Use the method in your own area

You need three sets of points for one region and one year:

| Points | Example |
|---|---|
| **Sites** you want to score | old fields, restoration sites, rangeland plots |
| **Near-natural** reference points | protected areas, intact vegetation that stayed stable over several years |
| **Transformed** reference points | active cropland, built-up land |

Use at least a few hundred reference points of each kind, from the same ecosystem type or bioregion as your sites.

### Step 1. Get the embeddings (Google Earth Engine)

The AlphaEarth embeddings are free in Earth Engine. This Python snippet adds the 64 embedding values (bands
`A00`–`A63`) to each of your points:

```python
import ee

ee.Initialize(project="your-ee-project")
points = ee.FeatureCollection("projects/your-ee-project/assets/my_points")

embeddings = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
              .filterDate("2022-01-01", "2023-01-01")
              .mosaic())
table = embeddings.sampleRegions(collection=points, scale=10, geometries=True)
ee.batch.Export.table.toDrive(table, description="embeddings_2022", fileFormat="CSV").start()
```

### Step 2. Score your sites (Python)

Install the environment as in [Setup](#setup), then run Python from the repository root with `pixi run python`.
Load the 64 values of each point set into an array with one row per point (for example with pandas), then:

```python
import numpy as np
from condition.whiten import fit_whitener
from condition.core import cosine_dists_to_set, knn_score, bootstrap_ci, classify

# X_sites, X_natural, X_converted: arrays with 64 columns (bands A00 to A63)

# Put all points on one scale (shrunk whitening, as in the article)
whiten = fit_whitener(np.vstack([X_natural, X_sites]), shrink=0.625)
G, B, S = whiten(X_natural), whiten(X_converted), whiten(X_sites)

k = 25            # number of nearest reference points
threshold = 0.5   # set your own; see the note below
rng = np.random.default_rng(0)

for site in S:
    d_natural = cosine_dists_to_set(site, G)
    d_converted = cosine_dists_to_set(site, B)
    dor, lo, hi = bootstrap_ci(lambda g, b: knn_score(g, b, k),
                               d_natural, d_converted, n_boot=200, rng=rng)
    print(f"DoR {dor:.2f} (95% interval {lo:.2f}-{hi:.2f}): {classify(dor, lo, hi, threshold)}")
```

`classify` returns `regenerating` (near-natural), `indistinguishable` (indeterminate) or `degraded` (severely
degraded); the class table above maps the names.

> [!TIP]
> **Choosing the threshold.** A DoR of 0.5 means that a site is equally similar to both reference sets. In the
> article, each bioregion has its own threshold: the value that best separates held-out near-natural points from
> held-out transformed points (Youden's J). You can do the same with a subset of your reference points that you
> keep out of the reference sets.

This example is the core of the method. The full South African version in
[`workflow/common/scorer.py`](workflow/common/scorer.py) adds the following:

- Reference points within 3 km of the scored pixel are not used, so that a pixel is not compared with its own
  neighbours.
- Two more comparison sets: near-natural land of adjacent bioregions, and land with invasive alien plants. The
  three DoRs are combined into one score.
- Rules for which near-natural points are references: stable over 2017–2025, away from old fields, and with no
  invasive alien plants.

The article's trend step is
[`workflow/trends/trends_mann_kendall.py`](workflow/trends/trends_mann_kendall.py): Mann-Kendall test
(p < 0.05, as in the original trajectory map) and Theil-Sen slope per pixel, then seven trend classes. Its
functions `mk_sen` and `classify` work on any array with one row of annual values per pixel.
[`trends_hamed_rao.py`](workflow/trends/trends_hamed_rao.py) repeats the test with a correction for
serial correlation (Hamed-Rao), as a sensitivity analysis.

---

## 3. Reproduce the article

### Setup

You need [git](https://git-scm.com/) and [pixi](https://pixi.sh). pixi installs Python, GDAL and every other
package at the exact versions used for the article, on Windows, Linux or macOS.

```bash
git clone --recurse-submodules https://github.com/Geethen/RECOVER.git
cd RECOVER
pixi install --locked     # the exact package set of the article runs
pixi run test             # quick check, no network needed
```

<details>
<summary><b>Earth Engine and Rust set-up</b> (for the data-extraction steps, and for faster stages 2 and 4)</summary>

- **Earth Engine.** The extraction steps use the `gee` environment (`pixi run -e gee ...`) and an authenticated
  Earth Engine account (`earthengine authenticate`). Set `EE_PROJECT` to your Earth Engine project: copy
  `.env.example` to `.env`, fill it in and export it (bash: `set -a; source .env; set +a`; PowerShell:
  `$env:EE_PROJECT = "your-project"`), because pixi does not read `.env` files. Never commit `.env`. The extraction
  scripts read input assets under `projects/ee-gsingh/assets/RECOVER/` (abandoned-cropland layer, SANLC 2022,
  NIAPS, bioregions). Ask for access, or upload your own copies and change the asset paths.
- **Rust kernels (optional).** Stage 2 runs on Linux, macOS and Windows. On Windows,
  `workflow/scoring/score_oldfields.py` can use faster Rust kernels: `cd condition/rust_kernels && pixi run build`
  copies `condition_rs.dll` next to its Python wrapper. Without the DLL, or with `DOR_RUST=0`, the script uses its
  numpy/numba path, which gives the same results (the kernel tests check this) but runs more slowly.
- **knndm Rust kernels (strongly recommended for stage 4).** The spatial cross-validation folds come from
  [pyKNNDM](https://github.com/Geethen/pyKNNDM). Without its Rust kernels, pyKNNDM uses a pure-Python k-means, which
  gives bit-identical folds but takes hours for each large bioregion (bioregion 63: 29 s with the kernels, more
  than 6 h without). On Windows, `cd condition/rust_kernels && pixi run build-knndm` (needs git and access to
  GitHub) builds them at the commit pinned in `pixi.toml`, and the root environment loads them through
  `KNNDM_RS_LIB`. On Linux or macOS, install Rust, run `cargo build --release` in a checkout of pyKNNDM at the
  pinned commit and set `KNNDM_RS_LIB` to `target/release/libknndm_rs.so` (`.dylib` on macOS). A library built
  from another commit can fail to load. The fold builder warns when it runs without the kernels.

</details>

### Run the stages

Run from the repository root, one stage at a time and in the order of the table: each stage reads the outputs
of the stages before it. The sensitivity summary of stage 5 needs up to about 30 GB of memory, so use a machine
with 32 GB of RAM and do not run two stages at once.
On a 14-core laptop, stage 2 took about 3.5 h (with the stage-2 Rust kernels) plus 2.5 h for the sensitivity runs,
stage 3 about 5 min, stage 4 under 1 h (with the knndm kernels) and stage 5 about 2 h. The committed files in
`results/` and `results/tuning/nested_v3/` are the reference values: compare your rerun with them
(`git diff results/` shows every change). [`workflow/README.md`](workflow/README.md) lists every script.

| Stage | Command | Output |
|---|---|---|
| 1. Inputs | scripts in `workflow/inputs/` (see [Input data](#input-data); needs network, Earth Engine and Source Cooperative) | embeddings, sample points, trend inputs |
| 2. Scores | `pixi run scores`, then `pixi run scores-sensitivity` (three sensitivity runs that stage 5 reads) | DoR, 95% interval and class for every old-field pixel and sample point, 2022 |
| 3. Trends | `pixi run trends` | Mann-Kendall GPP and height trends, and the Hamed-Rao version that later stages also read |
| 4. Evaluation | `pixi run evaluate`, and `pixi run evaluate-expert` if you have the expert points | spatial cross-validation per bioregion, nested cross-validation, agreement with expert labels |
| 5. Numbers | `pixi run numbers` | `results/headline_numbers.json` and the other summaries, supplementary tables |
| 6. Figures | `pixi run -e gee python workflow/figures/example_imagery.py`, then `pixi run figures` | `results/figures/`; numbered as in the article (Fig1 … FigS12) in `results/figures/article/` |
| 7. Maps | `pixi run maps` | `results/map_layers/` |

The settings are `CONFIGS["v3_k25"]` in [`workflow/common/scorer.py`](workflow/common/scorer.py): k = 25
neighbours, whitening shrinkage 0.625, a 5% stability cut, a 2 km old-field buffer, a power mean (p = −10) of the
three contrast pools, adjacent-bioregion points more than 28.5 km from the boundary, and at least 35 reference
points per pool. These settings were tuned with nested spatial cross-validation and Bayesian optimisation
([`workflow/tuning/nested_search.py`](workflow/tuning/nested_search.py), separate environment in
`workflow/tuning/optenv/`). The trial logs are committed, so you do not need to rerun the tuning.

<details>
<summary><b>Input data</b></summary>

Large inputs are not in git. The scripts expect them in `data/` ([`workflow/common/paths.py`](workflow/common/paths.py)):

| Input | Path | Made by (`workflow/inputs/`) |
|---|---|---|
| GPP and short-vegetation height 2000–2022 per old-field pixel | `data/external/abandoned_ag_gpp_2000_2022_SA_filled.parquet` | `gpp_height_series.py`, then `oldfield_refill_*.py` |
| Bioregions, NIAPS and the 30 m grid (rasters) | `data/external/bioregions_30m.tif`, `niaps_binary_30m.tif`, `trajectory_classification_30m.tif` | national datasets; `trajectory_raster.py` |
| AlphaEarth annual embeddings 2017–2025 at every old-field pixel and at the national sample | `data/extracted/aef/` | `oldfield_points.py`, `oldfield_embeddings.py`, `sample_points.py`, `sample_round_*.py` |
| National sample with roles and natural-land criteria | `data/points/national_points_v3.parquet` | `sample_table.py`, `sample_table_merge_rounds.py`, `natural_criteria_*.py` |
| Embeddings of 2022 and 2025, NIAPS flags, old-field distances, the national sample with the field plots | `data/points/`: `emb_2022.parquet`, `emb_2025.parquet`, `niaps.parquet`, `niaps_national_v3.parquet`, `old_field_dist_v3.parquet`, `old_field_dist_points.parquet`, `points.parquet` | `embeddings_by_year.py`, `niaps_*_points.py`, `oldfield_distance.py` |
| Driver covariates (CHELSA climate, GEM slope, MODIS fire, landscape) | `data/points/driver_covariates.parquet` | `driver_covariates.py`, `driver_covariates_chelsa_gem.py` |
| Expert thicket-condition points (test set) | `data/extracted/aef/thicket/`, `data/points/test_points.parquet` | supplied by the data owners; not public |

Bioregion names are in `data/bioregion_names.csv` (in git). The public sources are AlphaEarth Foundations
embeddings (Source Cooperative), SANLC 2022, NIAPS, the 2018 national vegetation map bioregions, annual GPP and
vegetation-height products on Earth Engine, CHELSA V2.1, GEM-15 and MODIS burned area.
<!-- TODO before submission: add the Zenodo DOI of the derived input tables and the final layers. -->

</details>

<details>
<summary><b>Known gaps</b></summary>

- `pixi run evaluate` writes `results/crossval_bioregions_v3_oofw_reference_unoptimised.*` (Table S1 takes the
  old-field point counts from it) and the nested cross-validation of the validation figure. The `_caveat4`
  variant (bioregions 11 and 86) came from a separate run whose settings
  were not recorded; the committed JSON is the reference.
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
- The expert thicket-condition points are not public. Without them, `evaluate-expert` cannot run, and the expert
  panel of the validation figure (Fig. 7b) stays empty and Fig. S4 is not drawn; their committed references are
  `results/expert_years.json` and `results/expert_decomp/summary.txt`. The expert-correlation figure (Fig. S6) is
  rebuilt from the committed log `results/tuning/nested_v3/expert_corr.jsonl`.
  Every other stage runs from public data.
- Table S1 and Fig. 7a read the committed `results/crossval_bioregions_v3_oofw_*.json` and
  `results/tuning/nested_v3/fig5a_nested_outer.json`, so they run without a rerun of stage 4.

</details>

<details>
<summary><b>Repository layout</b></summary>

```text
pixi.toml, pixi.lock     # one locked conda-forge environment (Python 3.12, GDAL, NumPy, scikit-learn, ...)
condition/               # the `condition` package: whitening, DoR, spatial folds, Rust kernels; unit tests
aef_loader_plus/         # git submodule: AlphaEarth embedding reader (Source Cooperative COGs)
workflow/                # the article's workflow, one folder per stage (index: workflow/README.md)
├── common/              # shared modules: paths, the scorer and its settings, contrast pools
├── inputs/              # build the inputs (Earth Engine, AlphaEarth)
├── scoring/  trends/  evaluation/  tuning/
└── numbers/  sensitivity/  figures/  maps/
data/                    # inputs (not in git, except bioregion_names.csv)
results/                 # reference results the article's numbers come from; figures/, map_layers/, tuning/
docs/                    # README figure, extraction notes
```

The `research` branch holds the full research history (exploratory analyses, superseded settings and the earlier
RECOVER work). You do not need it to use or reproduce anything here.

</details>

<details>
<summary><b>For developers</b></summary>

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
- **Input datasets** keep their own licences (AlphaEarth Foundations embeddings, SANLC 2022, NIAPS, the national
  vegetation map, and the GPP and vegetation-height products).

To cite this work, see [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button). The article
reference will be added on publication.
