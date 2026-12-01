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
    R1["Near-natural reference land"] --> B
    R2["Three contrast pools:<br/>converted land (cropland, built-up),<br/>adjacent bioregions, invaded land"] --> B
    B --> C["Degree of regeneration (0–1)<br/>with a 95% interval"]
    C --> D{"Interval vs<br/>bioregion threshold"}
    D -->|above| E["Near-natural"]
    D -->|contains| F["Indeterminate"]
    D -->|below| G["Severely degraded"]
```

- **Embeddings.** Google's AlphaEarth Foundations model summarises one year of satellite data for each pixel as
  64 numbers. Pixels with similar land cover and vegetation structure get similar numbers.
- **Reference land.** For each bioregion we take near-natural points that stayed stable from 2017 to 2025 and lie
  away from old fields. Points with invasive alien plants are never used as near-natural references.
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
<p align="center"><sub><b>How the reference points are chosen and each pixel is scored</b> (Fig. S7 of the article).
<b>a</b>, near-natural points become references only if they are stable, more than 2 km from old fields and free of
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
`pixi run gee-layers` (see [section 3](#3-reproduce-the-article)).

**Open them in QGIS, R or Python:** the files are standard GeoTIFFs. Values are stored as integers to keep the
files small, and each band carries its scale factor (for example 0.0001 for DoR) in the file. QGIS and R
(`terra::rast`) apply the scale for you, so do not multiply again. In Python, `rasterio` returns the stored
integers: mask the no-data value, then multiply by `src.scales[i]`, or open the file with
`rioxarray.open_rasterio(path, mask_and_scale=True)`. Check one value: DoR must lie between 0 and 1.

**Open them in Google Earth Engine:** upload each file as an image asset, then paste
[`gee_load.js`](condition_sa/v8/results/gee_layers/gee_load.js) into the Code Editor. It names the bands, applies
the scales and shows the condition classes.

The [layer README](condition_sa/v8/results/gee_layers/README.md) lists every band, its scale and no-data value,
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

Install the environment as in [Setup](#setup), then run Python from `condition_sa/` with `pixi run python`.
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
[`condition_sa/v8/deploy.py`](condition_sa/v8/deploy.py) adds the following:

- Reference points within 3 km of the scored pixel are not used, so that a pixel is not compared with its own
  neighbours.
- Two more comparison sets: near-natural land of adjacent bioregions, and land with invasive alien plants. The
  three DoRs are combined into one score.
- Rules for which near-natural points are references: stable over 2017–2025, away from old fields, and with no
  invasive alien plants.

The article's trend step is
[`condition_sa/v8/30_trajectory_gpp_svh.py`](condition_sa/v8/30_trajectory_gpp_svh.py): Mann-Kendall test
(p < 0.05, as in the original trajectory map) and Theil-Sen slope per pixel, then seven trend classes. Its
functions `mk_sen` and `classify` work on any array with one row of annual values per pixel.
[`50_trajectory_hamed_rao.py`](condition_sa/v8/50_trajectory_hamed_rao.py) repeats the test with a correction for
serial correlation (Hamed-Rao), as a sensitivity analysis.

---

## 3. Reproduce the article

### Setup

You need [git](https://git-scm.com/) and [pixi](https://pixi.sh). pixi installs Python, GDAL and every other
package at the exact versions used for the article, on Windows, Linux or macOS.

```bash
git clone --recurse-submodules https://github.com/Geethen/RECOVER.git
cd RECOVER/condition_sa
pixi install --locked     # the exact package set of the article runs
pixi run test             # quick check, no network needed
```

<details>
<summary><b>Earth Engine and Rust set-up</b> (only for the data-extraction and stage-2 steps)</summary>

- **Earth Engine.** The extraction steps use the `gee` environment (`pixi run -e gee ...`) and an authenticated
  Earth Engine account (`earthengine authenticate`). Set `EE_PROJECT` to your Earth Engine project: copy
  `.env.example` to `.env`, fill it in and export it (`set -a; source ../.env; set +a`), because pixi does not
  read `.env` files. Never commit `.env`. The extraction scripts read input assets under
  `projects/ee-gsingh/assets/RECOVER/` (abandoned-cropland layer, SANLC 2022, NIAPS, bioregions). Ask for access,
  or upload your own copies and change the asset paths.
- **Rust kernels (optional).** Stage 2 (`v8/41_v8_local.py`) runs on Linux, macOS and Windows. On Windows it can
  use faster Rust kernels from `pipeline/rust_kernels`: `cd pipeline/rust_kernels && pixi run build` copies
  `condition_rs.dll` next to its Python wrapper. Without the DLL, or with `V8_RUST=0`, the script uses its
  numpy/numba path, which gives the same results (the kernel tests check this) but runs more slowly.

</details>

### Run the stages

Run from `condition_sa/`. Each stage reads the outputs of the stage before it. The committed files in
`v8/results/` and `v8/bo/runs/nested_v3/` are the reference values: compare your rerun with them.

| Stage | Command | Output |
|---|---|---|
| 1. Data | scripts in [Input data](#input-data) (needs network, Earth Engine and Source Cooperative) | embeddings, sample points, trend inputs |
| 2. Scores | `pixi run paper-scores` (`paper-scores-allnat` for the all-naturals sensitivity analysis) | DoR, 95% interval and class for every pixel and sample point, 2022 |
| 3. Trends | `pixi run paper-trends` | Mann-Kendall GPP and height trends (Hamed-Rao version as a sensitivity analysis) |
| 4. Evaluation | `pixi run paper-eval` | spatial cross-validation per bioregion, agreement with expert labels, nested cross-validation |
| 5. Numbers | `pixi run paper-numbers` | `v8/results/paper_*.json`, supplementary tables |
| 6. Figures | `pixi run -e gee python v8/60a_example_imagery.py`, then `pixi run paper-figures` | `v8/figures/paper/` |
| 7. Maps | `pixi run gee-layers` | `v8/results/gee_layers/` |

The deployed settings are `CONFIGS["v3_k25"]` in [`v8/deploy.py`](condition_sa/v8/deploy.py): k = 25 neighbours,
whitening shrinkage 0.625, a 5% stability cut, a 2 km old-field buffer, a power mean (p = −10) of the three
comparison sets, adjacent-bioregion points more than 28.5 km from the boundary, and at least 35 reference points
per pool. These settings were tuned with nested spatial cross-validation and Bayesian optimisation
([`v8/bo/nested_driver_v3.py`](condition_sa/v8/bo/nested_driver_v3.py), separate environment in `v8/bo/optenv/`).
The trial logs are committed, so you do not need to rerun the tuning for stages 4–6.

<details>
<summary><b>Input data</b></summary>

Large inputs are not in git. The scripts expect them at these paths, relative to `condition_sa/`:

| Input | Path | Made by |
|---|---|---|
| AlphaEarth annual embeddings 2017–2025 at every abandoned pixel and at the national sample | `national/data/aef/` | `national/14_abandoned_points.py`, `15_extract_abandoned.py`, `11_`–`13_`, `19*_`/`20*_` (fill of empty tiles) |
| National sample with roles and natural-land criteria | `v8/data/national_points_v3.parquet` | `v8/00d_merge_sample2.py`, `national/22_`–`24_` |
| GPP and short-vegetation height 2000–2022 per abandoned pixel | `../data/abandoned_ag_gpp_2000_2022_SA_filled.parquet` | `scripts/extraction/abandoned_ag_extract.py`, then `national/20*_fill_points*.py` |
| NIAPS invasive-alien presence, bioregion ids (30 m) | `national/data/`, `v8/data/` | `scripts/analysis/extract_niaps_filter.py`, `scripts/extraction/extract_bioregion_ids.py`, `v8/12_other_cores.py` |
| Expert thicket-condition points (test set) | `national/data/aef/thicket/` | supplied by the data owners; not public |
| 30 m reference grid (geometry only) | `../data/trajectory_classification_30m.tif` | `scripts/processing/export_classification_geotiff.py` |

The public sources are AlphaEarth Foundations embeddings (Source Cooperative), SANLC 2022, NIAPS, the 2018
national vegetation map bioregions, and annual GPP and vegetation-height products on Earth Engine.
<!-- TODO before submission: add the Zenodo DOI of the derived input tables and the final layers. -->

</details>

<details>
<summary><b>Known gaps</b></summary>

- `pixi run paper-eval` writes `deploy_all_bioregions_v3_oofw_reference_unoptimised`, which Table S1 and Fig. 3
  read. The `_caveat4` variant (bioregions 11 and 86) came from a separate run whose environment settings were not
  recorded. The committed JSON is the reference.
- Stage 2 also scores 2025, because `57_hybrid_scope.py` reads both years. The article and the maps report 2022
  only. The 2025 results committed in `v8/results/` predate the deployed configuration.
- The expert thicket-condition points are not public. Without them, you can compare the expert-agreement results
  (stage 4, the expert panel of the validation figure and the expert-correlation supplementary figure) only with
  the committed reference JSON. Every other stage runs from public data.

</details>

<details>
<summary><b>Repository layout</b></summary>

```text
condition_sa/
├── pixi.toml, pixi.lock    # one locked conda-forge environment (Python 3.12, GDAL, NumPy, scikit-learn, ...)
├── aef_loader_plus/        # git submodule: AlphaEarth embedding reader (Source Cooperative COGs)
├── pipeline/               # `condition` package: whitening, k-NN DoR, trends, spatial folds, Rust kernels; tests
├── national/               # national sample, AlphaEarth extraction for every abandoned pixel, natural-land criteria
└── v8/                     # the deployed condition score and every analysis in the article
    ├── deploy.py, lib.py   # deployed configuration (CONFIG "v3_k25") and shared helpers
    ├── NN_*.py             # numbered analysis scripts (index: v8/SCRIPTS.md); docstrings give inputs, outputs, run command
    ├── bo/                 # nested spatial cross-validation and Bayesian optimisation of the settings
    └── results/            # reference result summaries (JSON/CSV/MD) that the article's numbers come from
scripts/                    # upstream Earth Engine extraction (GPP/height series, NIAPS, bioregion ids, 30 m grid)
data/                       # metadata of the 30 m grid; large inputs are not in git
```

| Branch | Content |
|---|---|
| `main` | Only the code, locked environment and reference results needed to reproduce the article, and the scripts that make its inputs. |
| `research` | The full research history: exploratory analyses, superseded configurations, benchmarks and the earlier RECOVER work (deep-learning reference model, trajectory clustering). |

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
- **Maps** (`v8/results/gee_layers/*.tif`) and other derived data: [CC BY 4.0](LICENSE-LAYERS). Credit the
  authors and cite the article when you use them.
- **Input datasets** keep their own licences (AlphaEarth Foundations embeddings, SANLC 2022, NIAPS, the national
  vegetation map, and the GPP and vegetation-height products).

To cite this work, see [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button). The article
reference will be added on publication.
