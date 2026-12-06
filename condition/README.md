# `condition`: the scoring package

This folder is the Python package `condition`. The article's scripts in [`../workflow/`](../workflow/)
import from it. pixi installs it automatically (`pixi install` in the repository root),
so `import condition` works in every `pixi run python ...` command.

For a short example that scores your own sites with this package, see
[Use the method in your own area](../README.md#2-use-the-method-in-your-own-area) in the main README.

## Modules the article uses

| Module | What it does | Main functions |
|---|---|---|
| [`whiten.py`](src/condition/whiten.py) | Puts all embeddings on one scale before distances are measured (shrunk whitening), so that no single embedding band dominates the distance | `fit_whitener`, `unit_rows` |
| [`_kernels.py`](src/condition/_kernels.py) | Fast (numba) version of the k-nearest mean, used to score millions of pixels | `topk_mean_rows` |
| [`folds.py`](src/condition/folds.py) | Spatial cross-validation folds (k-fold nearest-neighbour distance matching, knndm) | `knndm_folds` |

The deployed South African score is built from these parts in [`../workflow/common/scorer.py`](../workflow/common/scorer.py). That file
adds the reference-point rules, the three contrast pools and the deployed settings (`CONFIGS["v3_k25"]`). The trajectory
classes come from [`../workflow/trends/trends_mann_kendall.py`](../workflow/trends/trends_mann_kendall.py), not from `trend.py`.

## Module for your own sites

[`core.py`](src/condition/core.py) holds the DoR score for one site: mean cosine distance to the k nearest
reference and contrast points, its bootstrap 95% uncertainty interval and its class (`cosine_dists_to_set`, `knn_score`,
`bootstrap_ci`, `classify`). It is the same formula as `scorer.py` for one contrast pool, without the 3 km
exclusion zone, and the main README's own-area example uses it. It is copied unchanged from the
[DegreeofRecovery](https://github.com/Geethen/DegreeofRecovery) repository. The same code gives the same DoR only
with the same inputs, reference points and settings.

## Tests

```bash
cd RECOVER          # repository root
pixi run test        # unit tests, no data and no network
pixi run test-all    # also the slow and network tests
```

[`tests/test_workflow.py`](tests/test_workflow.py) checks that every workflow script compiles, runs the README example,
and checks the map-layer writer on a small synthetic image.

## Optional Rust kernels

[`rust_kernels/`](rust_kernels/) holds compiled inner loops that stage 2 of the article (`workflow/scoring/score_oldfields.py`)
uses when they are built. They build for Windows only; see [`rust_kernels/README.md`](rust_kernels/README.md).
Without them (or with `DOR_RUST=0`) the script uses its numpy/numba path, which gives the same results more
slowly, so stage 2 also runs on Linux and macOS.

## Other code in this folder

The package began as a pipeline for forest condition in Norway (olivinskog and kalklindeskog stands). It was then
adapted to an Eastern Cape pilot study; [`HISTORY.md`](HISTORY.md) lists those changes. The following
modules come from that earlier work. **The article does not use them**:
`trend.py`, `score.py`, `axis.py`, `refs.py`, `worldcover.py`, `membership.py`, `blocks.py`, `crs.py`, `aef.py`,
`aef_backend.py` and `paths.py`.

They are kept because the unit tests cover them and other modules import some of their helpers. The pipeline
scripts that used them (steps `00_` to `09_`), the Eastern Cape pilot and the full description of the Norwegian
pipeline are on the `research` branch.
