"""knndm folds, and which threshold a stand is classified by."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from condition.score import calibrate_threshold_blocked, threshold_for_folds

knndm = pytest.importorskip("knndm")

from condition.folds import control_folds, knndm_folds, stand_folds  # noqa: E402


def _clustered(n_clusters=40, per=15, spread=50.0, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, 50_000, (n_clusters, 2))
    return (np.repeat(centres, per, axis=0)
            + rng.normal(0, spread, (n_clusters * per, 2)))


def test_folds_are_0_based_and_cover_every_training_row():
    tr = _clustered()
    pred = np.random.default_rng(1).uniform(0, 50_000, (100, 2))
    r = knndm_folds(tr, pred, k=5, seed=1)
    assert r.fold.shape == (len(tr),)
    assert set(np.unique(r.fold)) == set(range(5))
    assert r.clustering == "hierarchical" and r.n_pred == 100


def test_far_predictions_buy_spatially_grouped_folds():
    # Prediction locations far from the clustered training data: random CV
    # would hold out a point whose cluster-mates are still in training, so
    # knndm must keep clusters together (far fewer groups than points).
    tr = _clustered()
    pred = np.random.default_rng(2).uniform(0, 50_000, (200, 2))
    r = knndm_folds(tr, pred, k=5, seed=1)
    assert isinstance(r.q, (int, np.integer)) and r.q < len(tr) / 2


def test_kmeans_takes_over_above_the_hierarchical_limit():
    tr = _clustered()
    pred = np.random.default_rng(3).uniform(0, 50_000, (50, 2))
    assert knndm_folds(tr, pred, k=5, seed=1, max_hierarchical=100).clustering == "kmeans"


def test_stand_folds_leave_predicted_stands_out():
    xy = _clustered(n_clusters=20, per=10)
    cent = pd.DataFrame({"poly_id": [f"s{i}" for i in range(len(xy))],
                         "cx": xy[:, 0], "cy": xy[:, 1]})
    train, pred = cent["poly_id"][:150], cent["poly_id"][150:]
    fold, res = stand_folds(cent, train, pred, k=5, seed=1)
    assert list(fold.index) == list(train) and res.n_pred == 50


def test_control_folds_only_label_control_pixels():
    xy = _clustered(n_clusters=20, per=10)
    cent = pd.DataFrame({"poly_id": [f"s{i}" for i in range(len(xy))],
                         "cx": xy[:, 0], "cy": xy[:, 1]})
    m = pd.DataFrame({"poly_id": cent["poly_id"],
                      "group": ["control"] * 150 + ["disturbed"] * 50})
    f = control_folds(m, cent, k=5, seed=1)
    assert f[:150].notna().all() and f[150:].isna().all()


def test_labelled_stands_out_of_fold_unlabelled_stands_pooled():
    # Folds 0 and 1 separate at 0.5; fold 2 alone would cut at 0.8. A labelled
    # stand in fold 2 must get the fold-0+1 fit; an unlabelled stand (no fold)
    # carries no label into any fit and gets the fit on all labels.
    s1 = [0.9] * 6 + [0.1] * 6
    scores = pd.Series(s1 + s1 + [0.85, 0.85, 0.75, 0.75])
    lab = ["good"] * 6 + ["bad"] * 6
    labels = pd.Series(lab + lab + ["good", "good", "bad", "bad"])
    folds = pd.Series([0] * 12 + [1] * 12 + [2] * 4)
    cal = calibrate_threshold_blocked(scores, labels, folds)
    thr = threshold_for_folds(pd.Series([2, pd.NA], dtype="Int64"), cal)
    assert thr[0] == pytest.approx(cal["by_block"]["2"])
    assert thr[1] == pytest.approx(cal["threshold"])
