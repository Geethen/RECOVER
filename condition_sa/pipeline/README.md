# `condition`: the scoring package

This folder is the Python package `condition`. The article's scripts in [`../v8/`](../v8/) and
[`../national/`](../national/) import from it. pixi installs it automatically (`pixi install` in `condition_sa/`),
so `import condition` works in every `pixi run python ...` command.

For a short example that scores your own sites with this package, see
[Use the method in your own area](../../README.md#2-use-the-method-in-your-own-area) in the main README.

## Modules the article uses

| Module | What it does | Main functions |
|---|---|---|
| [`whiten.py`](src/condition/whiten.py) | Puts all embeddings on one scale before distances are measured (shrunk whitening), so that no single embedding band dominates the distance | `fit_whitener`, `unit_rows` |
| [`core.py`](src/condition/core.py) | The degree-of-regeneration (DoR) score for one site: mean cosine distance to the k nearest near-natural and transformed reference points, its bootstrap 95% interval and its class | `cosine_dists_to_set`, `knn_score`, `bootstrap_ci`, `classify` |
| [`_kernels.py`](src/condition/_kernels.py) | Fast (numba) version of the k-nearest mean, used to score millions of pixels | `topk_mean_rows` |
| [`trend.py`](src/condition/trend.py) | Theil-Sen slope and Mann-Kendall test for each row of an annual time series | `theil_sen_mann_kendall`, `classify_trend` |
| [`folds.py`](src/condition/folds.py) | Spatial cross-validation folds (k-fold nearest-neighbour distance matching, knndm) | `knndm_folds` |
| [`score.py`](src/condition/score.py) | Threshold fitted with spatial blocks held out | `calibrate_threshold_blocked` |
| [`axis.py`](src/condition/axis.py) | One "naturalness" number per pixel and year (projection of the embedding onto the direction from transformed to near-natural land); used by `national/05_point_years.py` | `fit_axis`, `project` |

The deployed South African score is built from these parts in [`../v8/deploy.py`](../v8/deploy.py). That file
adds the reference-point rules, the three comparison sets and the deployed settings (`CONFIGS["v3_k25"]`).

`core.py` is copied unchanged from the
[DegreeofRecovery](https://github.com/Geethen/DegreeofRecovery) repository, so DoR values computed here and there
are directly comparable.

## Tests

```bash
cd condition_sa
pixi run test        # unit tests, no data and no network
pixi run test-all    # also the slow and network tests
```

[`tests/test_v8_paper.py`](tests/test_v8_paper.py) checks that every script of the article's pixi tasks compiles,
and checks the map-layer writer on a small synthetic image.

## Optional Rust kernels

[`rust_kernels/`](rust_kernels/) holds compiled inner loops that stage 2 of the article (`v8/41_v8_local.py`)
uses. They build for Windows only; see [`rust_kernels/README.md`](rust_kernels/README.md). No other stage needs
them.

## Other code in this folder

The package began as a pipeline for forest condition in Norway (olivinskog and kalklindeskog stands). It was then
adapted to an Eastern Cape pilot study; [`../CHANGES_SA.md`](../CHANGES_SA.md) lists those changes. The following
parts come from that earlier work. **The article does not use them**, and they need input data that is not in
this repository:

- [`scripts/`](scripts/) (steps `00_` to `09_`, also the pixi tasks `step00` … `step09`) and `run_all.sh`;
- the modules `refs.py`, `worldcover.py`, `membership.py`, `blocks.py`, `crs.py`, `aef.py`,
  `aef_backend.py` and `paths.py`.

They are kept because some tests and helper functions depend on them. The full description of the Norwegian
pipeline is in this file's history and on the `research` branch.
