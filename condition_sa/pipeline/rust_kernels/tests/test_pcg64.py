"""Bit-identity tests for the PCG64 + Lemire reimplementation and the fused
`boot_prefix_pcg64` kernel.

Two tiers:
  - stream-only tests (`pcg64_integers_u32`): need only numpy, so they run in
    both the pixi test env and the geo env.
  - fused-kernel tests (`boot_prefix_pcg64` vs `condition._kernels.boot_prefix`):
    need `condition.score` (numba, pandas), which the pixi env does not have.
    Skipped there; run with the geo python
    (`/c/Users/geethen.singh/.pixi/envs/geo/python.exe -m pytest tests/test_pcg64.py`).
"""
from __future__ import annotations

import ctypes
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import condition_rs  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

try:
    from condition import _kernels as numba_kernels
    from condition import score as condition_score
    _HAVE_CONDITION = numba_kernels.AVAILABLE
except Exception:  # pragma: no cover -- pixi env lacks numba/pandas
    _HAVE_CONDITION = False

from _capture import capture_boot_prefix_call, rng_at  # noqa: E402

needs_condition = pytest.mark.skipif(
    not _HAVE_CONDITION,
    reason="needs condition.score + numba (pandas); run with the geo python",
)

BENCH_PKL = Path(__file__).parents[3] / "bench" / "kernels.pkl"


def _state_eq(a: dict, b: dict) -> bool:
    return (a["bit_generator"] == b["bit_generator"]
            and a["state"]["state"] == b["state"]["state"]
            and a["state"]["inc"] == b["state"]["inc"]
            and a["has_uint32"] == b["has_uint32"]
            and a["uinteger"] == b["uinteger"])


def test_available():
    assert condition_rs.AVAILABLE


# ---------------------------------------------------------------------------
# Raw stream: pcg64_integers_u32 vs rng.integers(0, c, size=n, dtype=int32)
# ---------------------------------------------------------------------------

_SEEDS = [0, 1, 2, 12345, 999999, 2**63 - 1]
_C_VALUES = [1, 2, 3, 32, 1323, 2045, 2**31 - 1]
_SIZES = [0, 1, 2, 3, 7, 23, 4097]  # 0 and 1 are edge cases; 4097 is "odd" and >1 buffer's worth


@pytest.mark.parametrize("c", _C_VALUES)
@pytest.mark.parametrize("seed", _SEEDS)
def test_stream_matches_numpy(seed, c):
    n = 137
    ref_rng = np.random.default_rng(seed)
    got_rng = np.random.default_rng(0)
    got_rng.bit_generator.state = ref_rng.bit_generator.state

    ref = ref_rng.integers(0, c, size=n, dtype=np.int32)
    got = condition_rs.pcg64_integers_u32(got_rng, c, n)

    np.testing.assert_array_equal(ref, got)
    assert _state_eq(ref_rng.bit_generator.state, got_rng.bit_generator.state)


@pytest.mark.parametrize("n", _SIZES)
@pytest.mark.parametrize("c", [1, 2, 2045])
def test_stream_matches_numpy_odd_sizes(c, n):
    ref_rng = np.random.default_rng(7)
    got_rng = np.random.default_rng(0)
    got_rng.bit_generator.state = ref_rng.bit_generator.state

    ref = ref_rng.integers(0, c, size=n, dtype=np.int32)
    got = condition_rs.pcg64_integers_u32(got_rng, c, n)

    np.testing.assert_array_equal(ref, got)
    assert _state_eq(ref_rng.bit_generator.state, got_rng.bit_generator.state)


@pytest.mark.parametrize("c", _C_VALUES)
def test_stream_matches_numpy_with_has_uint32_primed(c):
    """Prime the generator into a `has_uint32 == 1` state before the draw
    under test, so the buffered-uint32 path is exercised, not just the
    fresh-draw path."""
    ref_rng = np.random.default_rng(31)
    ref_rng.integers(0, 2**31 - 1, size=3, dtype=np.int32)  # odd count -> has_uint32 ends at 1
    assert ref_rng.bit_generator.state["has_uint32"] == 1

    got_rng = np.random.default_rng(0)
    got_rng.bit_generator.state = ref_rng.bit_generator.state

    n = 89
    ref = ref_rng.integers(0, c, size=n, dtype=np.int32)
    got = condition_rs.pcg64_integers_u32(got_rng, c, n)

    np.testing.assert_array_equal(ref, got)
    assert _state_eq(ref_rng.bit_generator.state, got_rng.bit_generator.state)


def test_c_equals_one_consumes_no_state():
    """`rng.integers(0, 1, ...)` returns all zeros and must not advance the
    generator at all (matches `random_bounded_uint32_fill`'s `rng == 0`
    branch, which never calls `next_uint32`)."""
    ref_rng = np.random.default_rng(5)
    st_before = ref_rng.bit_generator.state
    got_rng = np.random.default_rng(0)
    got_rng.bit_generator.state = st_before

    got = condition_rs.pcg64_integers_u32(got_rng, 1, 1000)
    assert np.all(got == 0)
    assert _state_eq(st_before, got_rng.bit_generator.state)


def test_stream_matches_numpy_c_equals_2_31_boundary():
    """`high = 2**31` is the largest bound `dtype=np.int32` can represent
    (samples run up to `high - 1 == 2**31 - 1`, the largest positive int32);
    `_C_VALUES` only goes up to `2**31 - 1`, so pin the boundary itself too."""
    seed = 12345
    n = 23
    c = 2 ** 31
    ref_rng = np.random.default_rng(seed)
    got_rng = np.random.default_rng(0)
    got_rng.bit_generator.state = ref_rng.bit_generator.state

    ref = ref_rng.integers(0, c, size=n, dtype=np.int32)
    got = condition_rs.pcg64_integers_u32(got_rng, c, n)

    np.testing.assert_array_equal(ref, got)
    assert _state_eq(ref_rng.bit_generator.state, got_rng.bit_generator.state)


# ---------------------------------------------------------------------------
# boot_prefix_pcg64 argument validation (wrapper + DLL backstop) -- no numba
# needed, since this only exercises the argument-checking paths, not the
# prefix walk itself.
# ---------------------------------------------------------------------------

def _valid_boot_prefix_args():
    """c=4, n_ids=3, t_len=3: a small, self-consistent (remap, Lr, V) that
    `boot_prefix_pcg64` accepts, for tests that only care about argument
    validation."""
    remap = np.array([0, 1, -1, 2], dtype=np.int64)
    Lr = np.array([0, 1, 2], dtype=np.int64)
    V = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    return dict(n_boot=10, c=4, remap=remap, Lr=Lr, V=V, k=2, n_ids=3)


def test_boot_prefix_accepts_valid_boundary_values():
    """`-1` and `n_ids - 1` in `remap`, and `0` and `n_ids - 1` in `Lr`, are
    the legal boundary values -- confirm the new range check doesn't reject
    them (only truly out-of-range entries)."""
    rng = np.random.default_rng(0)
    args = _valid_boot_prefix_args()
    out, ok, idx_bad = condition_rs.boot_prefix_pcg64(rng, **args)
    assert out.shape == (args["n_boot"],)
    assert ok.shape == (args["n_boot"],)


@pytest.mark.parametrize("bad_value", [-2, 3])  # < -1, or == n_ids
def test_boot_prefix_rejects_out_of_range_remap(bad_value):
    rng = np.random.default_rng(0)
    args = _valid_boot_prefix_args()
    args["remap"] = args["remap"].copy()
    args["remap"][2] = bad_value
    with pytest.raises(ValueError, match="remap"):
        condition_rs.boot_prefix_pcg64(rng, **args)


@pytest.mark.parametrize("bad_value", [-1, 3])  # < 0, or == n_ids
def test_boot_prefix_rejects_out_of_range_lr(bad_value):
    rng = np.random.default_rng(0)
    args = _valid_boot_prefix_args()
    args["Lr"] = args["Lr"].copy()
    args["Lr"][1] = bad_value
    with pytest.raises(ValueError, match="Lr"):
        condition_rs.boot_prefix_pcg64(rng, **args)


def test_boot_prefix_rejects_multidim_remap():
    rng = np.random.default_rng(0)
    args = _valid_boot_prefix_args()
    args["remap"] = args["remap"].reshape(2, 2)
    with pytest.raises(ValueError, match="remap"):
        condition_rs.boot_prefix_pcg64(rng, **args)


def test_boot_prefix_rejects_multidim_lr():
    rng = np.random.default_rng(0)
    args = _valid_boot_prefix_args()
    args["Lr"] = args["Lr"].reshape(1, 3)
    with pytest.raises(ValueError, match="Lr"):
        condition_rs.boot_prefix_pcg64(rng, **args)


def test_boot_prefix_rejects_multidim_v():
    rng = np.random.default_rng(0)
    args = _valid_boot_prefix_args()
    args["V"] = args["V"].reshape(1, 3)
    with pytest.raises(ValueError, match="V"):
        condition_rs.boot_prefix_pcg64(rng, **args)


def _call_dll_directly(n_boot, c, remap, Lr, V, k, n_ids):
    """Call `condition_rs._lib.boot_prefix_pcg64` straight through ctypes,
    bypassing the Python wrapper's own validation entirely, to pin the DLL's
    own defense-in-depth argument checking (lib.rs return codes 2 and 3):
    even with a hostile caller, out-of-range indices and size overflows must
    come back as a plain nonzero return code, never a crash.

    `out`/`ok`/`idx_out` are deliberately tiny fixed-size buffers, not
    `n_boot`/`n_boot * c`-long: every case exercised here is expected to be
    rejected before the DLL ever slices into them (bad `remap`/`Lr` is caught
    right after the null checks; a size overflow is caught before that), and
    keeping them tiny lets the overflow case use an `n_boot`/`c` that could
    never really be allocated."""
    t_len = V.shape[0]
    out = np.empty(1, dtype=np.float64)
    ok = np.empty(1, dtype=np.uint8)
    idx_out = np.empty(1, dtype=np.int32)
    new_state_hi, new_state_lo = ctypes.c_uint64(), ctypes.c_uint64()
    new_has_uint32, new_uinteger = ctypes.c_int32(), ctypes.c_uint32()
    return condition_rs._lib.boot_prefix_pcg64(
        0, 0, 1, 0, 0, 0,
        n_boot, c,
        remap, Lr, V, t_len,
        k, n_ids,
        out, ok, idx_out,
        ctypes.byref(new_state_hi), ctypes.byref(new_state_lo),
        ctypes.byref(new_has_uint32), ctypes.byref(new_uinteger),
    )


def test_boot_prefix_dll_rejects_bad_remap_directly():
    args = _valid_boot_prefix_args()
    remap = args["remap"].copy()
    remap[2] = args["n_ids"]  # == n_ids, out of range
    rc = _call_dll_directly(args["n_boot"], args["c"], remap, args["Lr"], args["V"],
                             args["k"], args["n_ids"])
    assert rc == 2


def test_boot_prefix_dll_rejects_bad_lr_directly():
    args = _valid_boot_prefix_args()
    Lr = args["Lr"].copy()
    Lr[0] = -1  # out of range
    rc = _call_dll_directly(args["n_boot"], args["c"], args["remap"], Lr, args["V"],
                             args["k"], args["n_ids"])
    assert rc == 2


def test_boot_prefix_dll_rejects_size_overflow_directly():
    """`n_boot * c` must not silently wrap a 64-bit `usize`; the DLL is
    expected to catch this itself (return code 3) before touching `idx_out`
    at all, well before this many rows could ever really be allocated."""
    args = _valid_boot_prefix_args()
    huge = 2 ** 33
    rc = _call_dll_directly(huge, huge, args["remap"], args["Lr"], args["V"],
                             args["k"], args["n_ids"])
    assert rc == 3


# ---------------------------------------------------------------------------
# Fused kernel vs numba boot_prefix, on the same (remap, Lr, V, k, n_ids)
# ---------------------------------------------------------------------------

def _check_fused_matches(table, n_boot, k, seed):
    """Drive `condition.score._boot_knn_mean` for real (capturing whatever it
    passes to numba `boot_prefix`), then feed the identical prefix into our
    Rust kernel from the same starting rng state, and compare everything:
    values, ok mask, the not-ok idx rows, the final rng state, and (as an
    end-to-end sanity check) the fully-assembled result including the
    `_boot_exact` fallback.
    """
    rngA = np.random.default_rng(seed)
    rngB = rng_at(rngA.bit_generator.state)

    captured, ref_result = capture_boot_prefix_call(
        condition_score, numba_kernels, table, n_boot, k, rngA)
    if captured is None:
        pytest.skip("table too small: _boot_knn_mean took the _boot_exact fast path")

    c = len(table)
    out_rs, ok_rs, idx_bad = condition_rs.boot_prefix_pcg64(
        rngB, n_boot, c, captured["remap"], captured["Lr"], captured["V"],
        captured["k"], captured["n_ids"])

    np.testing.assert_array_equal(captured["out"], out_rs)  # NaN-free by construction where ok
    np.testing.assert_array_equal(captured["ok"], ok_rs)
    if not captured["ok"].all():
        np.testing.assert_array_equal(captured["idx"][~captured["ok"]], idx_bad)
    assert _state_eq(rngA.bit_generator.state, rngB.bit_generator.state)

    final = out_rs.copy()
    if not ok_rs.all():
        final[~ok_rs] = condition_score._boot_exact(table, idx_bad, k)
    np.testing.assert_array_equal(final, ref_result)


@needs_condition
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("c,k", [(60, 5), (60, 8), (200, 5), (600, 5), (2045, 25)])
def test_fused_matches_numba_synthetic(seed, c, k):
    rng = np.random.default_rng(1000 + seed)
    table = rng.random((c, k)) * 3.0
    # Pad ~15% of clusters with +inf in their tail slots, like a real
    # `_cluster_knn_table` row for a cluster with fewer than k references --
    # this shrinks the finite candidate prefix and makes not-ok rows likelier.
    short = rng.random(c) < 0.15
    n_short = int(short.sum())
    if n_short:
        drop = rng.integers(1, k + 1, size=n_short)
        for row, d in zip(np.flatnonzero(short), drop):
            table[row, k - d:] = np.inf
    _check_fused_matches(table, n_boot=2000, k=k, seed=seed)


@needs_condition
def test_fused_matches_numba_small_prefix_forces_fallback():
    """A prefix with `T` far smaller than what `_boot_knn_mean` would itself
    choose isn't reachable through the public API, but `_boot_exact`
    reachability doesn't depend on how `T` was chosen -- so build a case
    where padding makes the *effective* candidate prefix tiny relative to
    `c`, which reliably produces both ok and not-ok rows."""
    rng = np.random.default_rng(42)
    c, k = 300, 5
    table = np.full((c, k), np.inf)
    # Only a handful of clusters actually have real references.
    real = rng.choice(c, size=6, replace=False)
    table[real] = rng.random((6, k)) * 3.0
    _check_fused_matches(table, n_boot=3000, k=k, seed=7)


@needs_condition
def test_real_captured_inputs_sample():
    """A sample of the 432 real captured `_boot_knn_mean` calls
    (`bench/kernels.pkl`), each replayed through the fused kernel from its
    exact captured rng state. The full 432 are covered by
    `tests/bench_pcg64.py` (also reports the (a) vs (b) timing)."""
    if not BENCH_PKL.exists():
        pytest.skip(f"{BENCH_PKL} not found")
    rec = pickle.loads(BENCH_PKL.read_bytes())
    sample = rec["boot"][::17][:25]  # spread across the file, not just the head
    assert sample, "no captured boot calls to sample"
    n_checked = 0
    for table, n_boot, k, st, _ref in sample:
        rngA = rng_at(st)
        rngB = rng_at(st)
        captured, ref_result = capture_boot_prefix_call(
            condition_score, numba_kernels, table, n_boot, k, rngA)
        if captured is None:
            continue  # this particular call took the _boot_exact fast path
        n_checked += 1
        c = len(table)
        out_rs, ok_rs, idx_bad = condition_rs.boot_prefix_pcg64(
            rngB, n_boot, c, captured["remap"], captured["Lr"], captured["V"],
            captured["k"], captured["n_ids"])
        np.testing.assert_array_equal(captured["out"], out_rs)
        np.testing.assert_array_equal(captured["ok"], ok_rs)
        if not captured["ok"].all():
            np.testing.assert_array_equal(captured["idx"][~captured["ok"]], idx_bad)
        assert _state_eq(rngA.bit_generator.state, rngB.bit_generator.state)
        final = out_rs.copy()
        if not ok_rs.all():
            final[~ok_rs] = condition_score._boot_exact(table, idx_bad, k)
        np.testing.assert_array_equal(final, ref_result)
    assert n_checked > 0, "sample never exercised the boot_prefix path -- widen the sample"
