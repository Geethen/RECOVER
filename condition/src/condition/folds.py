"""Cross-validation folds by k-fold nearest-neighbour distance matching (knndm).

Why not the spatial blocks. `condition.blocks` cuts single-linkage clusters of
stand centroids at 5 km. Over the Norwegian AOI that gave 66 localities; over
the SA pilot the 90 m sample squares sit so densely that the chain runs through
almost the whole AOI, and one block ends up holding all 400 cultivated stands,
629 natural ones and 374 of the 375 abandoned fields. Leaving that block out
leaves no cultivated label to fit on, so a "leave-block-out" threshold either
abstains for the stands the pilot is about or quietly falls back to a fit on
their own block. A block is a statement about the map; what the held-out set
has to imitate is the *prediction task*.

knndm (Linnenbrink et al. 2024, `CAST::knndm`; here its bit-exact Python port,
wired in through pixi.toml) builds exactly
that: k folds of the labelled stands whose held-out -> training nearest-
neighbour distances match the distances from the stands being PREDICTED (the
unlabelled ones) to their nearest labelled stand. On the SA pilot that is a
median of 0.66 km, against 0.36 km between labelled stands, and knndm buys the
difference by grouping the 2,446 labelled stands into ~1,400 spatial clusters
before dealing them into folds -- every fold then holds both classes.

**Geographic, with a feature-space diagnostic.** One knndm call matches one
distance; `CAST::knndm` never combines spaces. The folds are geographic --
spatial autocorrelation is the leak a held-out estimate must not ride on --
and the same matching is run in embedding space as a diagnostic only. On the
SA pilot it settles on ~2,444 clusters of 2,446, i.e. random CV: the abandoned
fields are no further from the labels in embedding space than the labels are
from each other, so embedding-space extrapolation is not what the validation
has to guard against there.

**Where the folds are used, and where they are not.** They decide which
labelled stands a threshold is fitted without (`condition.score.
calibrate_threshold_blocked`) and they are the resampling unit of every
validation interval. A stand with no label is not in any fold: nothing it
contributes can leak into a fitted threshold, so it is classified with the fit
on ALL labels -- the final model. Blocks are kept for what they describe, the
locality, e.g. "does the score separate the classes within one locality".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["FoldResult", "knndm_folds", "stand_folds", "centroids_of", "control_folds",
           "KNNDM_K", "KNNDM_SEED",
           "MAX_HIERARCHICAL"]

KNNDM_K = 10                # CAST's default
KNNDM_SEED = 42
# hclust needs the full n x n distance matrix: ~6.4 GB at 40,000 points. Above
# this many training points the folds are built with kmeans, CAST's own advice
# for large data; which one was used is recorded with the result.
MAX_HIERARCHICAL = 10_000


@dataclass
class FoldResult:
    """Folds 0..k-1 for each training row, plus what knndm reports about them."""

    fold: np.ndarray
    W: float
    q: int | str
    method: str
    clustering: str
    k: int
    seed: int
    space: str
    n_train: int
    n_pred: int
    messages: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """JSON-ready description (everything but the fold vector)."""
        return {"W": float(self.W), "q": self.q if isinstance(self.q, str) else int(self.q),
                "method": self.method, "clustering": self.clustering, "k": self.k,
                "seed": self.seed, "space": self.space, "n_train": self.n_train,
                "n_pred": self.n_pred, "messages": list(self.messages)}


_WARNED = False


def _warn_if_python_backend() -> None:
    """Warn once when knndm runs without its Rust kernels: same folds, but hours instead of seconds per large region."""
    global _WARNED
    if _WARNED:
        return
    _WARNED = True
    try:                                   # knndm internals: never let the check itself break the folds
        from knndm import _backend
        slow = _backend.get("auto").name == "python"
    except Exception:
        return
    if slow:
        import warnings
        warnings.warn("knndm is using its pure-Python backend (Rust kernels not found or not loadable; see "
                      "KNNDM_RS_LIB). Folds are identical but large bioregions take hours. Build the kernels with "
                      "`cd condition/rust_kernels && pixi run build-knndm` (Windows), or run `cargo build --release` in "
                      "pyKNNDM and set KNNDM_RS_LIB to target/release/libknndm_rs.so (.dylib on macOS).",
                      RuntimeWarning, stacklevel=3)


def knndm_folds(train: np.ndarray, pred: np.ndarray, k: int = KNNDM_K,
                seed: int = KNNDM_SEED, space: str = "geographical",
                max_hierarchical: int = MAX_HIERARCHICAL) -> FoldResult:
    """knndm folds for `train` rows, matched to the `pred` -> `train` distances.

    `train` and `pred` are (n, 2) projected coordinates for
    `space="geographical"` or (n, p) feature tables for `space="feature"`.
    `seed` reproduces `set.seed(seed); CAST::knndm(...)` in R.
    """
    from knndm import knndm  # optional dependency, see pixi.toml
    _warn_if_python_backend()

    train = np.asarray(train, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(train) < k:
        raise ValueError(f"need at least k={k} training rows, got {len(train)}")
    if len(pred) == 0:
        raise ValueError("knndm needs prediction locations to match; got none")
    clustering = "hierarchical" if len(train) <= max_hierarchical else "kmeans"
    r = knndm(train, pred, space=space, k=k, clustering=clustering, seed=seed)
    # knndm labels folds 1..k; 0-based here, like every other index in Python
    fold = np.asarray(r.clusters).astype(np.int64) - 1
    return FoldResult(fold=fold, W=float(r.W), q=r.q, method=str(r.method),
                      clustering=clustering, k=k, seed=seed, space=space,
                      n_train=len(train), n_pred=len(pred), messages=list(r.messages))


def stand_folds(centroids: pd.DataFrame, train_ids, pred_ids, k: int = KNNDM_K,
                seed: int = KNNDM_SEED) -> tuple[pd.Series, FoldResult]:
    """Geographic knndm folds for stands: (poly_id -> fold, result).

    `centroids` has `poly_id, cx, cy` in a projected CRS. Stands in `pred_ids`
    only shape the target distance distribution and get no fold.
    """
    c = centroids.drop_duplicates("poly_id").set_index("poly_id")[["cx", "cy"]]
    tr = c.loc[list(dict.fromkeys(train_ids))]
    pr = c.loc[list(dict.fromkeys(p for p in pred_ids if p in c.index))]
    res = knndm_folds(tr.to_numpy(), pr.to_numpy(), k=k, seed=seed)
    return pd.Series(res.fold, index=tr.index, name="cv_fold"), res


def centroids_of(poly_geo) -> pd.DataFrame:
    """`poly_id, cx, cy` from a projected GeoDataFrame of stands."""
    c = poly_geo.geometry.centroid
    return pd.DataFrame({"poly_id": poly_geo["poly_id"].to_numpy(),
                         "cx": c.x.to_numpy(), "cy": c.y.to_numpy()})


def control_folds(m: pd.DataFrame, centroids: pd.DataFrame, k: int = KNNDM_K,
                  seed: int = KNNDM_SEED) -> pd.Series:
    """knndm fold of each CONTROL pixel's stand, NA elsewhere.

    For the Hansen check of the trajectory gate (`condition.trend.
    held_out_gate_rates`): the gate is calibrated on Hansen-clean control
    stands and applied to every other stand, so the controls are the training
    set and the other stands the prediction set the folds are matched to.
    """
    ctrl = m["group"] == "control"
    train = m.loc[ctrl, "poly_id"].unique()
    pred = np.setdiff1d(m["poly_id"].unique(), train)
    out = pd.Series(pd.NA, index=m.index, dtype="Int64")
    if len(train) < k or not len(pred):
        return out
    fold, _ = stand_folds(centroids, train, pred, k=k, seed=seed)
    out[ctrl] = m.loc[ctrl, "poly_id"].map(fold).astype("Int64")
    return out
