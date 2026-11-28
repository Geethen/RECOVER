# RECOVER: condition of abandoned cropland in South Africa

This repository holds the code for the manuscript on the condition and degree of regeneration of abandoned cropland
in South Africa. The code scores every abandoned 30 m pixel against near-natural reference land with AlphaEarth
annual embeddings. It also classifies the GPP and vegetation-height trends from 2000 to 2022 and writes the final
map layers.

## Branches

| Branch | Content |
|---|---|
| `main` | The code, locked environment and reference results needed to reproduce the manuscript's numbers, figures and map layers. |
| `research` | The full research history: exploratory analyses, superseded configurations, benchmarks and the earlier RECOVER work (deep-learning reference model, trajectory clustering). Use it to trace how a decision was made. |

## Layout

```text
condition_sa/
├── pixi.toml, pixi.lock    # one locked conda-forge environment (Python 3.12, GDAL, NumPy, scikit-learn, ...)
├── aef_loader_plus/        # git submodule: AlphaEarth embedding reader (Source Cooperative COGs)
├── pipeline/               # `condition` package: whitening, k-NN DoR, spatial folds, Rust kernels; unit tests
├── national/               # national sample, AlphaEarth extraction for every abandoned pixel, natural-land criteria
└── v8/                     # the deployed condition score and every paper analysis
    ├── deploy.py, lib.py   # deployed configuration (CONFIG "v3_k25") and shared helpers
    ├── NN_*.py             # numbered analysis scripts (index: v8/SCRIPTS.md); docstrings give inputs, outputs, run command
    ├── bo/                 # nested spatial cross-validation and Bayesian optimisation of the settings
    └── results/            # reference result summaries (JSON/CSV/MD) that the manuscript numbers come from
scripts/                    # upstream Earth Engine extraction (GPP/SVH series, NIAPS, bioregion ids, 30 m grid)
data/                       # small inputs (ecoregion table); large inputs are not in git
```

## Setup

You need [git](https://git-scm.com/) and [pixi](https://pixi.sh).

```bash
git clone --recurse-submodules https://github.com/Geethen/RECOVER.git
cd RECOVER/condition_sa
pixi install --locked          # the exact package set of the paper runs
pixi run test                  # unit tests, no network
```

The Earth Engine steps use the `gee` environment (`pixi run -e gee ...`) and an authenticated Earth Engine
account (`earthengine authenticate`). Set `EE_PROJECT` to your Earth Engine project: copy the repository's
`.env.example` to `.env`, fill it in and export it (`set -a; source ../.env; set +a`), because pixi does not read
`.env` files. Never commit `.env`. The extraction scripts read input assets under
`projects/ee-gsingh/assets/RECOVER/` (abandoned-cropland layer, SANLC 2022, NIAPS, bioregions). They must be
shared with your account, or you must upload your own copies and change the asset paths.

Stage 2 (`v8/41_v8_local.py`) needs the Rust kernels in `pipeline/rust_kernels`. They have their own pixi workspace
and build for Windows (x86_64-pc-windows-gnu) only: `cd pipeline/rust_kernels && pixi run build` copies
`condition_rs.dll` next to its Python wrapper. The other stages run on Linux, macOS and Windows.

## Input data

Large inputs are not in git. The scripts expect them at these paths, relative to `condition_sa/`:

| Input | Path | Made by |
|---|---|---|
| AlphaEarth annual embeddings 2017–2025 at every abandoned pixel and at the national sample | `national/data/aef/` | `national/14_abandoned_points.py`, `15_extract_abandoned.py`, `11_`–`13_`, `19*_`/`20*_` (fill of empty tiles) |
| National sample with roles and natural-land criteria | `v8/data/national_points_v3.parquet` | `v8/00d_merge_sample2.py`, `national/22_`–`24_` |
| GPP and short-vegetation height 2000–2022 per abandoned pixel | `../data/abandoned_ag_gpp_2000_2022_SA_filled.parquet` | `scripts/extraction/abandoned_ag_extract.py`, then `national/20*_fill_points*.py` |
| NIAPS invasive-alien presence, bioregion ids (30 m) | `national/data/`, `v8/data/` | `scripts/analysis/extract_niaps_filter.py`, `scripts/extraction/extract_bioregion_ids.py`, `v8/12_other_cores.py` |
| Expert thicket-condition points (test set) | `national/data/aef/thicket/` | supplied by the data owners; not public |
| 30 m reference grid (geometry only) | `../data/trajectory_classification_30m.tif` | `scripts/processing/export_classification_geotiff.py` |

The public sources are AlphaEarth Foundations embeddings (Source Cooperative), SANLC 2022, NIAPS, the 2018 national
vegetation map bioregions, and annual GPP and vegetation-height products on Earth Engine.
<!-- TODO before submission: add the Zenodo DOI of the derived input tables and the final layers. -->

## Reproduce the paper

Run from `condition_sa/`. Each stage reads the outputs of the stage before it. See "Known gaps" for the results that need non-public inputs. The committed files in
`v8/results/` and `v8/bo/runs/nested_v3/` are the reference values: compare a rerun against them.

| Stage | Command | What it makes |
|---|---|---|
| 1. Data | scripts in the table above (network; Earth Engine and Source Cooperative) | embeddings, sample, trends input |
| 2. Scores | `pixi run paper-scores` (and `paper-scores-allnat` for the all-naturals sensitivity) | DoR, 95% interval and class for every pixel and sample point, 2022 |
| 3. Trends | `pixi run paper-trends` | Mann-Kendall / Hamed-Rao GPP and height trends |
| 4. Evaluation | `pixi run paper-eval` | spatial-CV separation per bioregion, expert-label agreement, nested-CV panel |
| 5. Numbers | `pixi run paper-numbers` | `v8/results/paper_*.json`, supplementary tables |
| 6. Figures | `pixi run -e gee python v8/60a_example_imagery.py`, then `pixi run paper-figures` | `v8/figures/paper/` |
| 7. Map layers | `pixi run gee-layers` | `v8/results/gee_layers/` (below) |

The tuning of the deployed settings (nested spatial cross-validation with Bayesian optimisation) uses a separate
optimiser environment in `v8/bo/optenv/`. See `v8/bo/nested_driver_v3.py`. Its trial logs are committed, so stages
4–6 do not need it to be rerun.

The deployed configuration is `CONFIGS["v3_k25"]` in `v8/deploy.py`. It uses k = 25 neighbours, whitening
shrinkage 0.625, a 5% stability cut, a 2 km old-field buffer, a power mean (p = −10) of the three bad-end terms,
adjacent bioregions beyond 28.5 km, and reference pools of at least 35 points.

## Map layers (Google Earth Engine)

`pixi run gee-layers` writes three Cloud-Optimised GeoTIFFs for 2022, with a README, a loader snippet
(`gee_load.js`) and a self-check against the manuscript numbers. The layers use EPSG:4326 at about 30 m and cover
the abandoned pixels in the paper's domain.

| File | Bands | Pyramiding |
|---|---|---|
| `condition_2022.tif` | DoR, 95% interval (lo, hi), bioregion threshold, 0–1 condition index | MEAN |
| `classes_2022.tif` | condition class (near-natural, indeterminate, severely degraded), trajectory group, trajectory class | MODE |
| `trends_2000_2022.tif` | GPP and height Theil-Sen slopes and Mann-Kendall p | MEAN |

## Development

- Hooks: [prek](https://prek.j178.dev/) (`uv tool install prek`, then `prek install`; `prek run --all-files`).
  The configuration is in `prek.toml`.
- Lint: `pixi run lint` (ruff, package code). CI (`.github/workflows/ci.yml`) runs prek and the unit tests.
- The repository follows the [NINA Python template](https://github.com/NINAnor/template-python): ruff, prek hooks,
  editorconfig, actions pinned by commit, and secrets kept out of git (`.env`). It uses pixi in place of uv
  because the geospatial stack needs conda-forge GDAL.

## Licence

- Code: [MIT](LICENSE).
- Map layers (`v8/results/gee_layers/*.tif`) and other derived data products: [CC BY 4.0](LICENSE-LAYERS).
  Credit the authors and cite the article when you use them.
- Input datasets keep their own licences (AlphaEarth Foundations embeddings, SANLC 2022, NIAPS, the national
  vegetation map, and the GPP and vegetation-height products).

## Citation

See `CITATION.cff`. The article reference will be added on publication.

## Known gaps

- `pixi run paper-eval` writes `deploy_all_bioregions_v3_oofw_reference_unoptimised`, the table Table S1 and
  Fig. 3 read. The `_caveat4` variant (bioregions 11 and 86) came from a separate run whose environment settings
  were not recorded. The committed JSON is the reference.
- Stage 2 also scores 2025, because `57_hybrid_scope.py` reads both years. The paper and the map layers report
  2022 only. The 2025 results committed in `v8/results/` predate the deployed configuration.
- The expert thicket-condition points are not public. Without them the expert-agreement results (stage 4, the
  expert panel of the validation figure and Fig. S expert correlation) can only be compared with the committed
  reference JSON, not rerun. Every other stage runs from public data.
