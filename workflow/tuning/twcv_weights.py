"""Target-weighted CV (TWCV) weights of the field calibration plots, used for the plot J of the tuning.

The plot folds of the optimisation are the 10 geographic k-NNDM folds of shared.Data.folds (plots against a 10,000-
point sample of the national near-natural + unlabelled domain). This script recomputes those folds, checks that
they equal the stored split (stage1_bioregion.split()["plot_fold"]), and computes knndm.twcv_weights for the plots
against the same prediction sample, so that plots in over-represented parts of the study area count less.
Inputs: data/points/ (via shared.Data), workflow/tuning/split.json.
Outputs: results/tuning/plot_twcv_weights.parquet (pid, fold, w), read by evaluator_fast.py.
Run: pixi run python workflow/tuning/twcv_weights.py
"""
import paths
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_bioregion as s1  # noqa: E402
from stage1_bioregion import shared  # noqa: E402
import knndm  # noqa: E402
from condition.folds import knndm_folds  # noqa: E402

OUT = paths.TUNING / "plot_twcv_weights.parquet"


def main():
    d = shared.Data()
    dom = d.P[(d.P["set"] == "national") & d.P["role"].isin(["good", "unlabelled"])]
    pred = dom[["x", "y"]].to_numpy()
    if len(pred) > 10_000:                              # as shared.Data.folds
        pred = pred[np.random.default_rng(shared.SEED).choice(len(pred), 10_000, replace=False)]
    fr = knndm_folds(d.xy_p, pred, k=10, seed=shared.SEED)
    fold = np.asarray(fr.fold)
    sp = s1.split()
    assert d.plots["pid"].tolist() == sp["plot_pids"], "plot order differs from the stored split"
    assert np.array_equal(fold, np.asarray(sp["plot_fold"])), "recomputed k-NNDM plot folds differ from the split"
    tw = knndm.twcv_weights(d.xy_p, pred, fold)
    w = np.asarray(tw.weights, float)
    out = pd.DataFrame({"pid": d.plots["pid"], "fold": fold, "w": w})
    OUT.parent.mkdir(exist_ok=True)
    out.to_parquet(OUT)
    print(f"{len(out)} plots; weights min {w.min():.3f} median {np.median(w):.3f} max {w.max():.3f}; "
          f"effective n {w.sum() ** 2 / (w ** 2).sum():.0f}; written {OUT}")


if __name__ == "__main__":
    main()
