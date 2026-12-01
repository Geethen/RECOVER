"""ctypes bindings for the Rust kernels in ../../src/lib.rs.

`AVAILABLE` is False when condition_rs.dll has not been built (`pixi run build`),
mirroring `condition._kernels`. The DLL only needs numpy on the Python side, so
any environment can import this package once the folder is on sys.path.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

__all__ = ["AVAILABLE", "topk_mean_rows", "pcg64_integers_u32", "boot_prefix_pcg64"]

_DLL = Path(__file__).with_name("condition_rs.dll")

try:
    _lib = ctypes.CDLL(str(_DLL))
    AVAILABLE = True
except OSError:  # pragma: no cover
    _lib = None
    AVAILABLE = False

_MASK64 = (1 << 64) - 1

if AVAILABLE:
    _f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    _lib.topk_mean_rows.argtypes = [_f32, ctypes.c_size_t, ctypes.c_size_t,
                                    ctypes.c_size_t, _f32, ctypes.c_size_t]
    _lib.topk_mean_rows.restype = ctypes.c_int

    _i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    _i64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    _f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    _u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    _u64 = ctypes.c_uint64
    _i32c = ctypes.c_int32
    _u32c = ctypes.c_uint32
    _sz = ctypes.c_size_t
    _pu64, _pi32c, _pu32c = ctypes.POINTER(_u64), ctypes.POINTER(_i32c), ctypes.POINTER(_u32c)

    _lib.pcg64_integers_u32.argtypes = [
        _u64, _u64, _u64, _u64, _i32c, _u32c,               # state, inc, has_uint32, uinteger
        _u32c, _sz, _i32,                                    # c, n, out
        _pu64, _pu64, _pi32c, _pu32c,                        # new_state, new_has_uint32, new_uinteger
    ]
    _lib.pcg64_integers_u32.restype = ctypes.c_int

    _lib.boot_prefix_pcg64.argtypes = [
        _u64, _u64, _u64, _u64, _i32c, _u32c,                # state, inc, has_uint32, uinteger
        _sz, _sz,                                            # n_boot, c
        _i64, _i64, _f64, _sz,                               # remap, Lr, V, t_len
        _sz, _sz,                                            # k, n_ids
        _f64, _u8, _i32,                                     # out, ok, idx_out
        _pu64, _pu64, _pi32c, _pu32c,                        # new_state, new_has_uint32, new_uinteger
    ]
    _lib.boot_prefix_pcg64.restype = ctypes.c_int


def topk_mean_rows(g: np.ndarray, k: int, n_threads: int = 0) -> np.ndarray:
    """Mean of `1 - g` over each row's k largest `g`; float32 (n,). 0 threads = all cores."""
    g = np.ascontiguousarray(g, dtype=np.float32)
    n, m = g.shape
    if n == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    if _lib.topk_mean_rows(g, n, m, k, out, n_threads) != 0:
        raise ValueError(f"topk_mean_rows: need 1 <= k <= {m}, got k={k}")
    return out


def _pcg64_parts(rng: np.random.Generator):
    """`rng.bit_generator.state` split into the (hi, lo) u64 halves the DLL wants."""
    st = rng.bit_generator.state
    if st["bit_generator"] != "PCG64":
        raise TypeError(f"needs a PCG64 Generator, got bit_generator={st['bit_generator']!r}")
    s, i = st["state"]["state"], st["state"]["inc"]
    return (s >> 64, s & _MASK64, i >> 64, i & _MASK64, st["has_uint32"], st["uinteger"])


def _pcg64_write_back(rng, state_hi, state_lo, inc_hi, inc_lo, has_uint32, uinteger) -> None:
    state = (int(state_hi) << 64) | int(state_lo)
    inc = (int(inc_hi) << 64) | int(inc_lo)
    rng.bit_generator.state = {
        "bit_generator": "PCG64",
        "state": {"state": state, "inc": inc},
        "has_uint32": int(has_uint32),
        "uinteger": int(uinteger),
    }


def pcg64_integers_u32(rng: np.random.Generator, c: int, n: int) -> np.ndarray:
    """Bit-identical to `rng.integers(0, c, size=n, dtype=np.int32)`, advancing
    `rng` (a PCG64 Generator) exactly as numpy would -- including the
    `has_uint32`/`uinteger` buffering. `c >= 1`.

    Exists to pin the raw draw stream + final generator state in isolation;
    `boot_prefix_pcg64` is the kernel meant for actual use in `score.py`.
    """
    state_hi, state_lo, inc_hi, inc_lo, has_uint32, uinteger = _pcg64_parts(rng)
    out = np.empty(n, dtype=np.int32)
    new_state_hi, new_state_lo = ctypes.c_uint64(), ctypes.c_uint64()
    new_has_uint32, new_uinteger = ctypes.c_int32(), ctypes.c_uint32()

    rc = _lib.pcg64_integers_u32(
        state_hi, state_lo, inc_hi, inc_lo, has_uint32, uinteger,
        c, n, out,
        ctypes.byref(new_state_hi), ctypes.byref(new_state_lo),
        ctypes.byref(new_has_uint32), ctypes.byref(new_uinteger),
    )
    if rc != 0:
        raise ValueError(f"pcg64_integers_u32: bad arguments (c={c}, n={n})")

    _pcg64_write_back(rng, new_state_hi.value, new_state_lo.value, inc_hi, inc_lo,
                       new_has_uint32.value, new_uinteger.value)
    return out


def boot_prefix_pcg64(
    rng: np.random.Generator,
    n_boot: int,
    c: int,
    remap: np.ndarray,
    Lr: np.ndarray,
    V: np.ndarray,
    k: int,
    n_ids: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused `rng.integers(0, c, size=(n_boot, c), dtype=np.int32)` (PCG64,
    Lemire) + the numba `boot_prefix` walk (`condition._kernels.boot_prefix`):
    the `(n_boot, c)` draw is never materialised, and `rng` (a PCG64
    Generator) is advanced exactly as the two-step path would (mutates
    `rng.bit_generator.state` in place).

    `remap`, `Lr`, `V` are exactly what `_boot_knn_mean` builds for
    `_kernels.boot_prefix` (`remap`: int64 (c,); `Lr`, `V`: int64/float64 (T,)).

    Returns `(out, ok, idx_bad)`:
      `out`: float64 (n_boot,), NaN where the prefix didn't reach `k`.
      `ok`: bool (n_boot,).
      `idx_bad`: int32 `(n_boot - ok.sum(), c)` -- the drawn rows for the
        `~ok` draws, in the same row order as `np.flatnonzero(~ok)`, i.e.
        exactly what the two-step path's `idx[~ok]` would have been.

    Drop-in replacement for::

        idx = rng.integers(0, c, size=(n_boot, c), dtype=np.int32)
        out, ok = _kernels.boot_prefix(idx, remap, Lr, V, k, n_ids)
        if not ok.all():
            out[~ok] = _boot_exact(table, idx[~ok], k)

    ::

        out, ok, idx_bad = condition_rs.boot_prefix_pcg64(
            rng, n_boot, c, remap, Lr, V, k, n_ids)
        if not ok.all():
            out[~ok] = _boot_exact(table, idx_bad, k)
    """
    remap = np.asarray(remap)
    Lr = np.asarray(Lr)
    V = np.asarray(V)
    if remap.ndim != 1 or remap.shape != (c,):
        raise ValueError(f"remap must have shape (c,) = ({c},), got {remap.shape}")
    if V.ndim != 1:
        raise ValueError(f"V must be 1-D, got shape {V.shape}")
    t_len = V.shape[0]
    if Lr.ndim != 1 or Lr.shape != (t_len,):
        raise ValueError(f"Lr and V must be 1-D and have the same length, got "
                          f"Lr.shape={Lr.shape}, V.shape={V.shape}")

    remap = np.ascontiguousarray(remap, dtype=np.int64)
    Lr = np.ascontiguousarray(Lr, dtype=np.int64)
    V = np.ascontiguousarray(V, dtype=np.float64)

    # Rust indexes `mult` (length n_ids) with `remap` (unmapped slots are -1,
    # skipped) and every `Lr` entry (always used); an out-of-range value would
    # be an out-of-bounds read/write in the DLL, so reject it here rather than
    # relying only on the Rust-side backstop (see lib.rs's `boot_prefix_pcg64`
    # return code 2).
    if remap.size and (int(remap.min()) < -1 or int(remap.max()) >= n_ids):
        raise ValueError(
            f"remap values must be in [-1, n_ids) = [-1, {n_ids}), got "
            f"min={int(remap.min())}, max={int(remap.max())}")
    if Lr.size and (int(Lr.min()) < 0 or int(Lr.max()) >= n_ids):
        raise ValueError(
            f"Lr values must be in [0, n_ids) = [0, {n_ids}), got "
            f"min={int(Lr.min())}, max={int(Lr.max())}")

    state_hi, state_lo, inc_hi, inc_lo, has_uint32, uinteger = _pcg64_parts(rng)
    out = np.empty(n_boot, dtype=np.float64)
    ok = np.empty(n_boot, dtype=np.uint8)
    idx_out = np.empty(n_boot * c, dtype=np.int32)  # meaningful only for ~ok rows
    new_state_hi, new_state_lo = ctypes.c_uint64(), ctypes.c_uint64()
    new_has_uint32, new_uinteger = ctypes.c_int32(), ctypes.c_uint32()

    rc = _lib.boot_prefix_pcg64(
        state_hi, state_lo, inc_hi, inc_lo, has_uint32, uinteger,
        n_boot, c,
        remap, Lr, V, t_len,
        k, n_ids,
        out, ok, idx_out,
        ctypes.byref(new_state_hi), ctypes.byref(new_state_lo),
        ctypes.byref(new_has_uint32), ctypes.byref(new_uinteger),
    )
    if rc != 0:
        # The checks above should make these unreachable from this wrapper;
        # they're a backstop in the DLL itself (see lib.rs's return-code doc).
        reason = {1: "bad/null arguments", 2: "out-of-range remap/Lr entry",
                  3: "n_boot * c overflows"}.get(rc, f"rc={rc}")
        raise ValueError(f"boot_prefix_pcg64: bad arguments ({reason})")

    _pcg64_write_back(rng, new_state_hi.value, new_state_lo.value, inc_hi, inc_lo,
                       new_has_uint32.value, new_uinteger.value)
    ok_bool = ok.astype(bool)
    idx_bad = idx_out.reshape(n_boot, c)[~ok_bool]
    return out, ok_bool, idx_bad


# ---------------------------------------------------------------- workflow/scoring/score_oldfields.py kernels (src/oldfield.rs)
# Raw pointers (c_void_p) instead of ndpointer: these are called once per 1 km cell, so the per-call
# argument checks matter; the wrappers make every array C-contiguous with the right dtype first.
if AVAILABLE:
    _vp, _d = ctypes.c_void_p, ctypes.c_double
    _lib.oldfield_boot_prefix.argtypes = [_vp, _sz, _sz, _vp, _vp, _d, _sz, _vp, _sz, _sz, _vp]
    _lib.oldfield_boot_prefix_rng.argtypes = [_vp, _sz, _sz, _vp, _vp, _d, _sz, _sz, _sz, _vp, _i32c, _u32c, _vp,
                                        _vp, _pi32c, _pu32c]
    _lib.oldfield_cell_shifts.argtypes = [_vp, _vp, _sz, _sz, _sz, _vp, _vp, _vp, _sz, _d, _vp]
    _lib.oldfield_excl_topk.argtypes = [_vp, _sz, _sz, _vp, _vp, _d, _sz, _vp]
    for _f in ("oldfield_boot_prefix", "oldfield_boot_prefix_rng", "oldfield_cell_shifts", "oldfield_excl_topk"):
        getattr(_lib, _f).restype = ctypes.c_int
    __all__ += ["oldfield_boot_prefix", "oldfield_boot_prefix_rng", "oldfield_cell_shifts", "oldfield_excl_topk"]


def _c(a, dt):
    return np.ascontiguousarray(a, dt)


def oldfield_boot_prefix(S, xyq, xyr, excl, L, mult, k):
    """sorted_dists + boot_topk of score_oldfields.py in one call. S = Zq @ Zr.T (n, m) float32 from BLAS;
    xyq (n, 2), xyr (m, 2) float64; mult (n_boot, m) int16 resample counts. Returns (n_boot, n) float64."""
    S, xyq, xyr, mult = _c(S, np.float32), _c(xyq, np.float64), _c(xyr, np.float64), _c(mult, np.int16)
    n, m = S.shape
    if mult.shape[1] != m or xyq.shape != (n, 2) or xyr.shape != (m, 2):
        raise ValueError("oldfield_boot_prefix: shape mismatch")
    out = np.empty((mult.shape[0], n), np.float64)
    rc = _lib.oldfield_boot_prefix(S.ctypes.data, n, m, xyq.ctypes.data, xyr.ctypes.data, float(excl), int(L),
                             mult.ctypes.data, mult.shape[0], int(k), out.ctypes.data)
    if rc:
        raise ValueError(f"oldfield_boot_prefix: error {rc}")
    return out


def oldfield_boot_prefix_rng(S, xyq, xyr, excl, L, rng, n_boot, k):
    """oldfield_boot_prefix with mult = score_oldfields.multiplicities(m, rng) drawn inside (rng: PCG64 Generator,
    advanced exactly as rng.integers(0, m, size=(n_boot, m)) would)."""
    S, xyq, xyr = _c(S, np.float32), _c(xyq, np.float64), _c(xyr, np.float64)
    n, m = S.shape
    if xyq.shape != (n, 2) or xyr.shape != (m, 2):
        raise ValueError("oldfield_boot_prefix_rng: shape mismatch")
    sh, sl, ih, il, has, uint = _pcg64_parts(rng)
    st = np.array([sh, sl, ih, il], np.uint64)
    ns = np.empty(2, np.uint64)
    nh, nu = ctypes.c_int32(), ctypes.c_uint32()
    out = np.empty((n_boot, n), np.float64)
    rc = _lib.oldfield_boot_prefix_rng(S.ctypes.data, n, m, xyq.ctypes.data, xyr.ctypes.data, float(excl), int(L),
                                 int(n_boot), int(k), st.ctypes.data, has, uint, out.ctypes.data, ns.ctypes.data,
                                 ctypes.byref(nh), ctypes.byref(nu))
    if rc:
        raise ValueError(f"oldfield_boot_prefix_rng: error {rc}")
    _pcg64_write_back(rng, ns[0], ns[1], ih, il, nh.value, nu.value)
    return out


_AGG_CODE = {"mean": 0, "min": 1, "harm": 2}


def oldfield_cell_shifts(mg, mb, point, combo_terms, combo_agg, eps):
    """scorer.ratios + scorer.combine for every combination + the 2.5 / 97.5 % 'linear' quantiles of
    boot - point (score_oldfields.shifts). mg (n_boot, n) f64; mb (n_terms, n_boot, n) f64; point (n_combo, n)
    f32; combo_terms (n_combo, n_terms) bool; combo_agg: "mean" / "min" / "harm" per combo. Returns (n_combo, 2)."""
    mg, mb, point = _c(mg, np.float64), _c(mb, np.float64), _c(point, np.float32)
    nb, n = mg.shape
    ct = _c(combo_terms, np.uint8)
    ca = np.array([_AGG_CODE[a] for a in combo_agg], np.uint8)
    if mb.shape[1:] != (nb, n) or point.shape != (len(ca), n) or ct.shape != (len(ca), mb.shape[0]):
        raise ValueError("oldfield_cell_shifts: shape mismatch")
    out = np.empty((len(ca), 2), np.float64)
    rc = _lib.oldfield_cell_shifts(mg.ctypes.data, mb.ctypes.data, mb.shape[0], nb, n, point.ctypes.data, ct.ctypes.data,
                             ca.ctypes.data, len(ca), float(eps), out.ctypes.data)
    if rc:
        raise ValueError(f"oldfield_cell_shifts: error {rc}")
    return out


def oldfield_excl_topk(S, xyq, xyr, excl, k):
    """scorer.knn_mean after its BLAS product S = Zq @ ascontiguousarray(Zr.T): k-NN mean of 1 - S with refs
    within excl of the probe left out, NaN when fewer than k remain. float32 (n,)."""
    S, xyq, xyr = _c(S, np.float32), _c(xyq, np.float64), _c(xyr, np.float64)
    n, m = S.shape
    if xyq.shape != (n, 2) or xyr.shape != (m, 2):
        raise ValueError("oldfield_excl_topk: shape mismatch")
    out = np.empty(n, np.float32)
    rc = _lib.oldfield_excl_topk(S.ctypes.data, n, m, xyq.ctypes.data, xyr.ctypes.data, float(excl), int(k), out.ctypes.data)
    if rc:
        raise ValueError(f"oldfield_excl_topk: error {rc}")
    return out
