"""Correctness + timing for `boot_prefix_pcg64` on the 432 real captured
`_boot_knn_mean` calls in `bench/kernels.pkl`.

Path (a): current pipeline -- `rng.integers(...)` + numba `boot_prefix`
          (`condition.score._boot_knn_mean`, unmodified).
Path (b): fused Rust kernel -- `boot_knn_mean_fused` below, which mirrors
          `_boot_knn_mean`'s own candidate-selection code verbatim and swaps
          only the draw + walk step for `condition_rs.boot_prefix_pcg64`.

Run with the geo python (numba + pandas are needed for `condition.score`; the
DLL itself only needs numpy):
    /c/Users/geethen.singh/.pixi/envs/geo/python.exe tests/bench_pcg64.py
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # .../condition_sa
sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
sys.path.insert(0, str(ROOT / "pipeline" / "src"))

import condition_rs  # noqa: E402
from condition import _kernels as numba_kernels  # noqa: E402
from condition import score as condition_score  # noqa: E402

# The Rust kernel is single-threaded by design (the PCG64 stream is
# inherently sequential; per the crate's brief, callers already parallelise
# across stands, so a per-call thread pool would just oversubscribe). Numba's
# `boot_prefix` defaults to `parallel=True`; swap in the single-threaded
# build so this is a single-thread-vs-single-thread comparison, matching how
# the pipeline actually calls it under a per-stand parallel outer loop.
numba_kernels.use_serial()


def rng_at(state):
    g = np.random.default_rng()
    g.bit_generator.state = state
    return g


def boot_knn_mean_fused(table, n_boot, k, rng):
    """Same contract as `condition_score._boot_knn_mean`, with the
    `rng.integers` draw + numba `boot_prefix` walk replaced by the fused Rust
    kernel. The candidate-selection code below (down to using the module's
    own `_BOOT_CANDIDATES`) is copied verbatim from `_boot_knn_mean` so both
    paths do identical work up to that one swap.
    """
    c = len(table)
    table = np.asarray(table, dtype=float)
    if c * k <= max(condition_score._BOOT_CANDIDATES * k, 256):
        idx = rng.integers(0, c, size=(n_boot, c), dtype=np.int32)
        return condition_score._boot_exact(table, idx, k)

    V = table.ravel()
    L = np.repeat(np.arange(c), k)
    T = max(condition_score._BOOT_CANDIDATES * k, 256)
    thr = np.partition(V, T - 1)[T - 1]
    cand = np.flatnonzero(V <= thr)
    keep = cand[np.argsort(V[cand], kind="stable")][:T]
    keep = keep[np.isfinite(V[keep])]
    if not len(keep):
        idx = rng.integers(0, c, size=(n_boot, c), dtype=np.int32)
        return condition_score._boot_exact(table, idx, k)
    V, L = np.ascontiguousarray(V[keep]), L[keep]

    ids, Lr = np.unique(L, return_inverse=True)
    remap = np.full(c, -1, dtype=np.int64)
    remap[ids] = np.arange(len(ids))
    Lr = np.ascontiguousarray(Lr)

    out, ok, idx_bad = condition_rs.boot_prefix_pcg64(rng, n_boot, c, remap, Lr, V, k, len(ids))
    if not ok.all():
        out[~ok] = condition_score._boot_exact(table, idx_bad, k)
    return out


def timeit(fn, reps=1):
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


rec = pickle.loads((ROOT / "bench" / "kernels.pkl").read_bytes())
calls = rec["boot"]
print(f"{len(calls)} captured _boot_knn_mean calls")

# warm the numba JIT before any timing
tbl0, nb0, k0, st0, _ = calls[1]
condition_score._boot_knn_mean(tbl0, nb0, k0, rng_at(st0))
boot_knn_mean_fused(tbl0, nb0, k0, rng_at(st0))

n_bad = 0
n_state_bad = 0
t_old = t_new = 0.0
for table, n_boot, k, st, _ref in calls:
    rngA = rng_at(st)
    rngB = rng_at(st)
    a = condition_score._boot_knn_mean(table, n_boot, k, rngA)
    b = boot_knn_mean_fused(table, n_boot, k, rngB)
    if not np.array_equal(a, b, equal_nan=True):
        n_bad += 1
    if rngA.bit_generator.state != rngB.bit_generator.state:
        n_state_bad += 1
    t_old += timeit(lambda: condition_score._boot_knn_mean(table, n_boot, k, rng_at(st)))
    t_new += timeit(lambda: boot_knn_mean_fused(table, n_boot, k, rng_at(st)))

print(f"_boot_knn_mean  {len(calls)} calls: old(rng.integers+numba) {t_old:.3f}s  "
      f"new(fused rust) {t_new:.3f}s  x{t_old / t_new:.2f}")
print(f"mismatching outputs: {n_bad}/{len(calls)}   mismatching final rng state: "
      f"{n_state_bad}/{len(calls)}")
