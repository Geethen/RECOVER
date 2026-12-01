"""Where the workflow reads its inputs and writes its results (all relative to the repository root).

  data/external/   inputs made outside this workflow: rasters (bioregions_30m.tif, niaps_binary_30m.tif,
                   trajectory_classification_30m.tif) and the GPP / vegetation-height series
                   (abandoned_ag_gpp_2000_2022_SA.parquet from Earth Engine; ..._SA_filled.parquet after the
                   empty tiles were re-extracted)
  data/extracted/  AlphaEarth embeddings and point lists written by workflow/inputs (aef/abandoned,
                   aef/sample2, aef/thicket, natural-land criteria)
  data/points/     the analysis tables: national sample with roles, embeddings per year, NIAPS flags,
                   expert test points
  results/         every table, JSON summary and map layer the article reports (committed reference values)
  results/figures/ the article's figures
  results/tuning/  trial logs of the nested Bayesian optimisation
Only data/bioregion_names.csv is in git; the rest of data/ is listed in the README ("Input data").
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / "workflow"
DATA = ROOT / "data"
EXTERNAL = DATA / "external"
EXTRACTED = DATA / "extracted"
POINTS = DATA / "points"
BIOREGION_NAMES = DATA / "bioregion_names.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TUNING = RESULTS / "tuning"
PACKAGE = ROOT / "condition"

# the `condition` package (installed by pixi) and the Rust kernel wrapper
for p in (PACKAGE / "src", PACKAGE / "rust_kernels" / "python"):
    if str(p) not in sys.path:
        sys.path.append(str(p))


def load_script(relpath: str, name: str | None = None):
    """Import another workflow script as a module, e.g. load_script("figures/main_figures.py")."""
    f = WORKFLOW / relpath
    spec = importlib.util.spec_from_file_location(name or f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
