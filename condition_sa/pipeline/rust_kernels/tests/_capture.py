"""Shared helper: capture the (idx, remap, Lr, V, k, n_ids) arguments
`condition.score._boot_knn_mean` passes to `condition._kernels.boot_prefix`,
plus its real (numba) result, so a test or benchmark can feed the identical
prefix into `condition_rs.boot_prefix_pcg64` without duplicating the
candidate-selection logic that builds it (`_boot_knn_mean` in score.py).

Only reads/imports `condition.score` and `condition._kernels` -- monkeypatches
`_kernels.boot_prefix` for the duration of one call and restores it, never
edits the pipeline.
"""
from __future__ import annotations

import numpy as np


def capture_boot_prefix_call(score_mod, kernels_mod, table, n_boot, k, rng):
    """Call `score_mod._boot_knn_mean(table, n_boot, k, rng)`, capturing the
    call it makes to `kernels_mod.boot_prefix` (if any -- small tables take the
    `_boot_exact` fast path instead and never call it).

    Returns `(captured, result)`:
      `captured`: None, or a dict with keys idx, remap, Lr, V, k, n_ids, out, ok
        (all copied, so later mutation of the real arrays can't affect them).
      `result`: `_boot_knn_mean`'s actual return value.
    """
    orig = kernels_mod.boot_prefix
    captured = {}

    def spy(idx, remap, Lr, V, k_, n_ids):
        out, ok = orig(idx, remap, Lr, V, k_, n_ids)
        captured["idx"] = idx.copy()
        captured["remap"] = remap.copy()
        captured["Lr"] = Lr.copy()
        captured["V"] = V.copy()
        captured["k"] = k_
        captured["n_ids"] = n_ids
        captured["out"] = out.copy()
        captured["ok"] = ok.copy()
        return out, ok

    kernels_mod.boot_prefix = spy
    try:
        result = score_mod._boot_knn_mean(table, n_boot, k, rng)
    finally:
        kernels_mod.boot_prefix = orig
    return (captured or None), result


def rng_at(state):
    g = np.random.default_rng()
    g.bit_generator.state = state
    return g
