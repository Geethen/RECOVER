//! Inner loops for `condition.score`, exported with a C ABI for ctypes.
//!
//! Each kernel reproduces the numba kernel of the same name in
//! `condition/_kernels.py` operation for operation, so results are
//! bit-identical. Threads come from `std::thread::scope` (no rayon: see
//! Cargo.toml). Return codes: 0 ok, 1 bad/null arguments, 2 an index array
//! (`remap`/`lr`) has an out-of-range entry, 3 a size computation (e.g.
//! `n_boot * c`) doesn't fit in a `usize`. The Python wrapper is expected to
//! validate its own inputs and raise `ValueError` before calling in (so 2/3
//! should never actually trigger there); the checks here are a defense-in-depth
//! backstop so the DLL itself can never be driven into out-of-bounds reads or
//! writes, done once up front rather than per-element in the hot loops.

use std::thread;

mod pcg64;
mod oldfield;
use pcg64::Pcg64;

/// `slice::from_raw_parts` requires a non-null, aligned pointer even for
/// `len == 0`; numpy/ctypes doesn't guarantee that for empty arrays, so every
/// pointer+length pair in this file goes through this instead.
unsafe fn slice_or_empty<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 { &[] } else { std::slice::from_raw_parts(ptr, len) }
}

unsafe fn slice_or_empty_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 { &mut [] } else { std::slice::from_raw_parts_mut(ptr, len) }
}

/// `true` iff every entry of `remap` is either `-1` or a valid index into a
/// `n_ids`-long array (`_boot_knn_mean` builds `remap` this way: `-1` or
/// `0..n_ids`). Checked once up front so the hot loop's
/// `mult.get_unchecked_mut(r as usize)` is provably in bounds.
fn remap_in_bounds(remap: &[i64], n_ids: usize) -> bool {
    remap.iter().all(|&r| r == -1 || (r >= 0 && (r as u64) < n_ids as u64))
}

/// `true` iff every entry of `xs` is a valid index into a `n_ids`-long array
/// (used for `Lr`, whose entries must be `< n_ids == mult.len()`). Checked
/// once up front so the hot loop's `mult.get_unchecked(lr[t] as usize)` is
/// provably in bounds.
fn indices_in_bounds(xs: &[i64], n_ids: usize) -> bool {
    xs.iter().all(|&r| r >= 0 && (r as u64) < n_ids as u64)
}

fn n_workers(requested: usize, rows: usize) -> usize {
    let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let w = if requested == 0 { avail } else { requested };
    w.clamp(1, rows.max(1))
}

/// Mean of `1 - g` over one row's k largest `g`, summed in descending-g order
/// in f64 and cast to f32 (the numba `_topk_mean_rows` loop body).
fn topk_mean_row(row: &[f32], buf: &mut [f32]) -> f32 {
    let k = buf.len();
    buf.fill(f32::NEG_INFINITY);
    for &v in row {
        if v > buf[k - 1] {
            let mut p = k - 1;
            while p > 0 && buf[p - 1] < v {
                buf[p] = buf[p - 1];
                p -= 1;
            }
            buf[p] = v;
        }
    }
    let mut acc = 0.0f64;
    for &b in buf.iter() {
        acc += (1.0f32 - b) as f64;
    }
    (acc / k as f64) as f32
}

/// `g`: C-contiguous (n, m) float32; `out`: n float32. `n_threads` 0 = all cores.
///
/// # Safety
/// `g` must point to n*m readable f32 and `out` to n writable f32.
#[no_mangle]
pub unsafe extern "C" fn topk_mean_rows(
    g: *const f32,
    n: usize,
    m: usize,
    k: usize,
    out: *mut f32,
    n_threads: usize,
) -> i32 {
    // Empty numpy arrays may carry dangling pointers, and there is no work to
    // do. Return before checking pointers or deriving a zero chunk size.
    if n == 0 {
        return 0;
    }
    if g.is_null() || out.is_null() || k == 0 || k > m {
        return 1;
    }
    let g = std::slice::from_raw_parts(g, n * m);
    let out = std::slice::from_raw_parts_mut(out, n);
    let workers = n_workers(n_threads, n);
    let chunk = n.div_ceil(workers);
    thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let g_chunk = &g[ci * chunk * m..(ci * chunk + out_chunk.len()) * m];
            s.spawn(move || {
                let mut buf = vec![0f32; k];
                for (o, row) in out_chunk.iter_mut().zip(g_chunk.chunks_exact(m)) {
                    *o = topk_mean_row(row, &mut buf);
                }
            });
        }
    });
    0
}

/// Raw PCG64 + Lemire stream: bit-identical to
/// `rng.integers(0, c, size=n, dtype=np.int32)` (`c >= 1`), flat and
/// row-major-compatible (numpy's fill loop is `for i in range(cnt)` over the
/// flattened output, so a `(n_boot, c)` draw is this same stream read in
/// `n_boot` chunks of `c`). Exists mainly to pin stream + final-state
/// equality directly (`tests/test_pcg64.py`); `boot_prefix_pcg64` below fuses
/// this with the numba `boot_prefix` walk for the real speed win.
///
/// State in/out follows `rng.bit_generator.state` for PCG64: the 128-bit LCG
/// `state`/`inc` each split into (hi, lo) `u64`s, plus the `next_uint32`
/// buffer (`has_uint32`, `uinteger`). `inc` never changes, so it is not
/// returned.
///
/// # Safety
/// `out` must point to `n` writable i32, and the four `new_*` pointers to one
/// writable value each.
#[no_mangle]
pub unsafe extern "C" fn pcg64_integers_u32(
    state_hi: u64,
    state_lo: u64,
    inc_hi: u64,
    inc_lo: u64,
    has_uint32: i32,
    uinteger: u32,
    c: u32,
    n: usize,
    out: *mut i32,
    new_state_hi: *mut u64,
    new_state_lo: *mut u64,
    new_has_uint32: *mut i32,
    new_uinteger: *mut u32,
) -> i32 {
    if c == 0 || (n > 0 && out.is_null()) || new_state_hi.is_null() || new_state_lo.is_null()
        || new_has_uint32.is_null() || new_uinteger.is_null()
    {
        return 1;
    }
    let out = slice_or_empty_mut(out, n);
    let state = ((state_hi as u128) << 64) | state_lo as u128;
    let inc = ((inc_hi as u128) << 64) | inc_lo as u128;
    let mut gen = Pcg64::from_state(state, inc, has_uint32 != 0, uinteger);
    let rng_bound = c - 1;
    for o in out.iter_mut() {
        *o = gen.bounded_u32(rng_bound) as i32;
    }
    let (s, _, h, u) = gen.export();
    *new_state_hi = (s >> 64) as u64;
    *new_state_lo = s as u64;
    *new_has_uint32 = h as i32;
    *new_uinteger = u;
    0
}

/// Fused `rng.integers(0, c, size=(n_boot, c), dtype=np.int32)` (PCG64,
/// Lemire) + the numba `boot_prefix` walk (`condition/_kernels.py`): the
/// `(n_boot, c)` draw is never materialised, only its multiplicities against
/// the `t_len`-long candidate prefix (`remap`, `lr`, `v` -- built the same
/// way `_boot_knn_mean` builds them for the numba kernel). Same output
/// contract as numba `boot_prefix(idx, remap, lr, v, k, n_ids)`: `out[b]` is
/// the kNN mean when the prefix reaches `k` (`ok[b] = 1`), NaN otherwise.
///
/// For rows with `ok[b] == 0`, that row's `c` drawn indices are written to
/// `idx_out[b*c .. (b+1)*c]` so Python's `_boot_exact` fallback can finish
/// them off exactly -- this is the *only* place a draw is materialised, and
/// only for the (rare) rows that need it. Rows with `ok[b] == 1` leave their
/// slice of `idx_out` untouched (uninitialised, from the caller's point of
/// view): read `idx_out` only through the same `~ok` mask numba's caller
/// already uses for `idx[~enough]`.
///
/// Advances the generator exactly as the two-step numpy path would; the
/// caller writes `new_state_hi`/`new_state_lo`/`new_has_uint32`/`new_uinteger`
/// back into `rng.bit_generator.state` (`inc` is unchanged and not returned).
///
/// Returns 0 on success, 1 for null/zero arguments, 2 if `remap` or `lr` has
/// an out-of-range entry (checked up front, not per-element in the loop
/// below), 3 if `n_boot * c` overflows `usize`.
///
/// # Safety
/// `remap` must point to `c` readable i64; `lr` and `v` to `t_len` readable
/// i64/f64; `out` to `n_boot` writable f64; `ok` to `n_boot` writable u8;
/// `idx_out` to `n_boot * c` writable i32 (once that product is known not to
/// overflow); the four `new_*` pointers to one writable value each.
#[no_mangle]
pub unsafe extern "C" fn boot_prefix_pcg64(
    state_hi: u64,
    state_lo: u64,
    inc_hi: u64,
    inc_lo: u64,
    has_uint32: i32,
    uinteger: u32,
    n_boot: usize,
    c: usize,
    remap: *const i64,
    lr: *const i64,
    v: *const f64,
    t_len: usize,
    k: usize,
    n_ids: usize,
    out: *mut f64,
    ok: *mut u8,
    idx_out: *mut i32,
    new_state_hi: *mut u64,
    new_state_lo: *mut u64,
    new_has_uint32: *mut i32,
    new_uinteger: *mut u32,
) -> i32 {
    if c == 0
        || k == 0
        || remap.is_null()
        || (n_boot > 0 && (out.is_null() || ok.is_null()))
        || new_state_hi.is_null()
        || new_state_lo.is_null()
        || new_has_uint32.is_null()
        || new_uinteger.is_null()
    {
        return 1;
    }
    // `n_boot * c` (the size of `idx_out`) and the per-row offsets `b * c`/
    // `(b + 1) * c` derived from it below must not silently wrap; check the
    // product fits in a `usize` once, up front, rather than per row.
    let idx_out_len = match n_boot.checked_mul(c) {
        Some(len) => len,
        None => return 3,
    };
    if idx_out_len > 0 && idx_out.is_null() {
        return 1;
    }
    let remap = slice_or_empty(remap, c);
    let lr = slice_or_empty(lr, t_len);
    let v = slice_or_empty(v, t_len);
    // Up-front bounds check so the hot loop's `get_unchecked`/`get_unchecked_mut`
    // on `mult` (indexed by `remap`/`lr` entries) are provably in bounds --
    // see item 1 of the hardening review: an out-of-range `remap`/`Lr` entry
    // must not reach an unchecked index.
    if !remap_in_bounds(remap, n_ids) || !indices_in_bounds(lr, n_ids) {
        return 2;
    }
    let out = slice_or_empty_mut(out, n_boot);
    let ok = slice_or_empty_mut(ok, n_boot);
    let idx_out = slice_or_empty_mut(idx_out, idx_out_len);

    let state = ((state_hi as u128) << 64) | state_lo as u128;
    let inc = ((inc_hi as u128) << 64) | inc_lo as u128;
    let mut gen = Pcg64::from_state(state, inc, has_uint32 != 0, uinteger);
    let rng_bound = (c - 1) as u32;
    let kk = k as i64;

    let mut mult = vec![0i64; n_ids];
    let mut row = vec![0i32; c];

    for b in 0..n_boot {
        // Two passes rather than one fused loop: draw generation is a
        // latency-bound recurrence (each draw needs the previous LCG state),
        // while the remap lookup below is a set of independent, prefetchable
        // reads. Measured faster split than interleaved on real captured
        // inputs (see README "Measured").
        for slot in row.iter_mut() {
            *slot = gen.bounded_u32(rng_bound) as i32;
        }
        mult.iter_mut().for_each(|m| *m = 0);
        for &d in row.iter() {
            // Safety: `d` is a `bounded_u32(c - 1)` draw, so `d < c ==
            // remap.len()`; `r`, when non-negative, is `< n_ids == mult.len()`
            // because `remap_in_bounds` checked every entry of `remap` up
            // front (not just the ones `_boot_knn_mean` is expected to pass).
            let r = *remap.get_unchecked(d as usize);
            if r >= 0 {
                *mult.get_unchecked_mut(r as usize) += 1;
            }
        }
        let mut cum = 0i64;
        let mut s = 0.0f64;
        let mut found = false;
        for t in 0..t_len {
            // Safety: `lr[t] < n_ids == mult.len()` because `indices_in_bounds`
            // checked every entry of `lr` up front.
            let w = *mult.get_unchecked(*lr.get_unchecked(t) as usize);
            let vt = *v.get_unchecked(t);
            if cum + w >= kk {
                out[b] = (s + (kk - cum) as f64 * vt) / k as f64;
                ok[b] = 1;
                found = true;
                break;
            }
            cum += w;
            s += w as f64 * vt;
        }
        if !found {
            out[b] = f64::NAN;
            ok[b] = 0;
            // Safety: `b < n_boot` so `b * c` and `(b + 1) * c` are both
            // `<= n_boot * c == idx_out_len` (checked up front not to
            // overflow `usize`), so this slice is in bounds.
            idx_out[b * c..(b + 1) * c].copy_from_slice(&row);
        }
    }

    let (s, _, h, u) = gen.export();
    *new_state_hi = (s >> 64) as u64;
    *new_state_lo = s as u64;
    *new_has_uint32 = h as i32;
    *new_uinteger = u;
    0
}
