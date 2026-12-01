//! Kernels for workflow/scoring/score_oldfields.py (the per-cell bootstrap intervals).
//!
//! Each kernel reproduces the numpy / numba path it replaces operation for
//! operation, so the outputs are bit-identical to it (pinned in
//! tests/test_oldfield.py). The matrix product `Zq @ Zr.T` stays in BLAS on the
//! Python side: its rounding depends on the BLAS blocking, so it is passed in.
//! Single-threaded: one call handles one 1 km cell (<= 16 probe rows), too
//! little work for thread start-up to pay; Python loops over cells.

use crate::pcg64::Pcg64;
use crate::{slice_or_empty, slice_or_empty_mut};

/// `numpy` 'linear' quantile (0 < q < 1) of the finite values `v` (reordered
/// in place); NaN when there are none. Same index, gamma and `_lerp` arithmetic as
/// `np.quantile(..., method="linear")`.
fn quantile_linear(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let cmp = |a: &f64, b: &f64| a.total_cmp(b);
    let virt = (n as f64 - 1.0) * q;
    if virt >= n as f64 - 1.0 {
        return *v.iter().max_by(|a, b| cmp(a, b)).unwrap();
    }
    let prev = virt.floor();
    let pi = prev as usize;
    // order statistics pi and pi + 1 (what numpy's partition picks)
    let (_, &mut a, rest) = v.select_nth_unstable_by(pi, cmp);
    let b = *rest.iter().min_by(|x, y| cmp(x, y)).unwrap();
    let t = virt - prev;
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// Bootstrap k-NN means from one cell's similarity block, fusing
/// `sorted_dists` (d = 1 - s in f32; refs within `excl` of the probe set to
/// +inf; the `L` smallest, ascending) with the numba `boot_topk` walk.
///
/// `s`: (n, m) f32 = Zq[rep] @ Zr.T; `xyq`: (n, 2) f64; `xyr`: (m, 2) f64;
/// `mult`: (n_boot, m) i16 resample counts; `out`: (n_boot, n) f64, NaN where
/// the finite prefix cannot supply k. Exclusion: dx*dx + dy*dy <= excl*excl
/// (what cKDTree.sparse_distance_matrix(r=excl) returns for p = 2).
/// Ties in d are ordered by reference index; they change nothing but the
/// order of equal terms in the sum.
///
/// # Safety
/// Pointers must cover the stated shapes.
#[no_mangle]
pub unsafe extern "C" fn oldfield_boot_prefix(
    s: *const f32,
    n: usize,
    m: usize,
    xyq: *const f64,
    xyr: *const f64,
    excl: f64,
    l_top: usize,
    mult: *const i16,
    n_boot: usize,
    k: usize,
    out: *mut f64,
) -> i32 {
    if n == 0 || n_boot == 0 {
        return 0;
    }
    if m == 0 || k == 0 || s.is_null() || xyq.is_null() || xyr.is_null() || mult.is_null() || out.is_null() {
        return 1;
    }
    let (nm, bm, bn) = match (n.checked_mul(m), n_boot.checked_mul(m), n_boot.checked_mul(n)) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return 3,
    };
    let s = slice_or_empty(s, nm);
    let xyq = slice_or_empty(xyq, 2 * n);
    let xyr = slice_or_empty(xyr, 2 * m);
    let mult = slice_or_empty(mult, bm);
    let out = slice_or_empty_mut(out, bn);
    boot_walk(s, n, m, xyq, xyr, excl, l_top, mult, n_boot, k, out);
    0
}

/// `oldfield_boot_prefix` with the resample counts drawn here: bit-identical to
/// `mult = multiplicities(m, rng)` (`rng.integers(0, m, size=(n_boot, m))`,
/// PCG64 + numpy's buffered Lemire; m == 1 draws nothing) followed by
/// `oldfield_boot_prefix`. `state` = (state_hi, state_lo, inc_hi, inc_lo), `has_uint32`,
/// `uinteger` in, the advanced generator out (`inc` does not change).
///
/// # Safety
/// Pointers must cover the stated shapes; `new_*` point to one writable value each.
#[no_mangle]
pub unsafe extern "C" fn oldfield_boot_prefix_rng(
    s: *const f32,
    n: usize,
    m: usize,
    xyq: *const f64,
    xyr: *const f64,
    excl: f64,
    l_top: usize,
    n_boot: usize,
    k: usize,
    state: *const u64,
    has_uint32: i32,
    uinteger: u32,
    out: *mut f64,
    new_state: *mut u64,
    new_has_uint32: *mut i32,
    new_uinteger: *mut u32,
) -> i32 {
    if m == 0 || m > u32::MAX as usize || k == 0 || state.is_null() || new_state.is_null()
        || new_has_uint32.is_null() || new_uinteger.is_null()
    {
        return 1;
    }
    let (nm, bm, bn) = match (n.checked_mul(m), n_boot.checked_mul(m), n_boot.checked_mul(n)) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return 3,
    };
    let st = slice_or_empty(state, 4);
    let mut gen = Pcg64::from_state(((st[0] as u128) << 64) | st[1] as u128,
                                    ((st[2] as u128) << 64) | st[3] as u128, has_uint32 != 0, uinteger);
    let mut mult = vec![0i16; bm];
    let bound = (m - 1) as u32;
    for b in 0..n_boot {
        let row = &mut mult[b * m..(b + 1) * m];
        for _ in 0..m {
            let j = gen.bounded_u32(bound) as usize;
            row[j] = row[j].wrapping_add(1);
        }
    }
    let (sv, _, h, u) = gen.export();
    let ns = slice_or_empty_mut(new_state, 2);
    ns[0] = (sv >> 64) as u64;
    ns[1] = sv as u64;
    *new_has_uint32 = h as i32;
    *new_uinteger = u;
    if n == 0 || n_boot == 0 {
        return 0;
    }
    if s.is_null() || xyq.is_null() || xyr.is_null() || out.is_null() {
        return 1;
    }
    let s = slice_or_empty(s, nm);
    let xyq = slice_or_empty(xyq, 2 * n);
    let xyr = slice_or_empty(xyr, 2 * m);
    let out = slice_or_empty_mut(out, bn);
    boot_walk(s, n, m, xyq, xyr, excl, l_top, &mult, n_boot, k, out);
    0
}

/// f32 -> u32 with the same order as `f32::total_cmp`.
#[inline]
fn order_key(d: f32) -> u32 {
    let b = d.to_bits();
    if b >> 31 == 1 { !b } else { b | 0x8000_0000 }
}

/// First prefix length tried; the walk rarely needs more (each draw stops after
/// k = 25 counts). A probe row whose walk runs off the end of this prefix gets
/// the full `l_top` prefix and is walked again from the start.
const STAGE: usize = 128;

/// Draws walked together (one f64 accumulator per lane).
const LANES: usize = 8;

/// One probe's `len` smallest keys, ascending, decoded to (d as f64, j). A key
/// packs (d, j) so that integer order = total_cmp on d, then reference index;
/// d = 1 - s, or +inf for references within the exclusion radius. A bounded
/// max-heap keeps the smallest keys in one pass; the exclusion test runs only
/// for references that could enter it (an excluded reference's true key, +inf,
/// is never smaller than its 1 - s key).
#[allow(clippy::too_many_arguments)]
fn prefix(srow: &[f32], qx: f64, qy: f64, xyr: &[f64], r2: f64, len: usize,
          heap: &mut std::collections::BinaryHeap<u64>, ds: &mut Vec<f64>, is: &mut Vec<usize>) {
    let inf = (order_key(f32::INFINITY) as u64) << 32;
    let mut head: Vec<u64>;
    if srow.len() < HEAP_MIN {
        // small pools: every key, then select (faster than the heap here)
        head = Vec::with_capacity(srow.len());
        for (j, &sv) in srow.iter().enumerate() {
            let dx = qx - xyr[2 * j];
            let dy = qy - xyr[2 * j + 1];
            head.push(if dx * dx + dy * dy <= r2 { inf | j as u64 }
                      else { ((order_key(1.0f32 - sv) as u64) << 32) | j as u64 });
        }
        if len < head.len() {
            head.select_nth_unstable(len - 1);
            head.truncate(len);
        }
    } else {
        head = smallest_heap(srow, qx, qy, xyr, r2, len, heap, inf);
    }
    head.sort_unstable();
    ds.clear();
    is.clear();
    for &key in head.iter() {
        let u = (key >> 32) as u32;
        ds.push(f32::from_bits(if u >> 31 == 1 { u & 0x7FFF_FFFF } else { !u }) as f64);
        is.push((key & 0xFFFF_FFFF) as usize);
    }
}

/// Pools at least this big use the bounded heap in `prefix`.
const HEAP_MIN: usize = 2048;

#[allow(clippy::too_many_arguments)]
fn smallest_heap(srow: &[f32], qx: f64, qy: f64, xyr: &[f64], r2: f64, len: usize,
                 heap: &mut std::collections::BinaryHeap<u64>, inf: u64) -> Vec<u64> {
    heap.clear();
    for (j, &sv) in srow.iter().enumerate() {
        let k0 = ((order_key(1.0f32 - sv) as u64) << 32) | j as u64;
        if heap.len() == len && k0 >= *heap.peek().unwrap() {
            continue;
        }
        let dx = qx - xyr[2 * j];
        let dy = qy - xyr[2 * j + 1];
        let key = if dx * dx + dy * dy <= r2 { inf | j as u64 } else { k0 };
        if heap.len() < len {
            heap.push(key);
        } else if key < *heap.peek().unwrap() {
            *heap.peek_mut().unwrap() = key;
        }
    }
    heap.drain().collect()
}

/// The numba `boot_topk` walk of one probe's prefix for one draw (`mb` = that
/// draw's counts). Returns (mean or NaN, ran off the end of the prefix).
#[inline]
fn walk(ds: &[f64], is: &[usize], mb: &[i16], k: usize) -> (f64, bool) {
    let (mut acc, mut c) = (0.0f64, 0usize);
    for t in 0..ds.len() {
        let d = ds[t];
        if !d.is_finite() {
            return (f64::NAN, false);
        }
        let w = mb[is[t]];
        if w <= 0 {
            continue;
        }
        let take = (w as usize).min(k - c);
        acc += take as f64 * d;
        c += take;
        if c == k {
            return (acc / k as f64, false);
        }
    }
    (f64::NAN, true)
}

#[allow(clippy::too_many_arguments)]
fn boot_walk(s: &[f32], n: usize, m: usize, xyq: &[f64], xyr: &[f64], excl: f64, l_top: usize,
             mult: &[i16], n_boot: usize, k: usize, out: &mut [f64]) {
    let l = l_top.min(m);
    let l1 = STAGE.min(l);
    let r2 = excl * excl;
    let mut heap = std::collections::BinaryHeap::with_capacity(l);
    let mut pre: Vec<(Vec<f64>, Vec<usize>)> = Vec::with_capacity(n);
    for r in 0..n {
        let (mut ds, mut is) = (Vec::with_capacity(l1), Vec::with_capacity(l1));
        prefix(&s[r * m..(r + 1) * m], xyq[2 * r], xyq[2 * r + 1], xyr, r2, l1, &mut heap, &mut ds, &mut is);
        pre.push((ds, is));
    }
    // Draws are walked LANES at a time without branches: a draw that already has
    // k counts (or a zero count) adds take = 0, and acc + 0 * d leaves acc's bits
    // unchanged, so every draw's sum is the same sequence of additions as in the
    // per-draw numba loop.
    let ku = k as u32;
    let mut redo = vec![false; n];
    let mut b0 = 0;
    while b0 < n_boot {
        let nl = LANES.min(n_boot - b0);
        let rows: [&[i16]; LANES] = std::array::from_fn(|q| {
            let b = b0 + q.min(nl - 1);
            &mult[b * m..(b + 1) * m]
        });
        for r in 0..n {
            let (ds, is) = (&pre[r].0, &pre[r].1);
            let mut acc = [0.0f64; LANES];
            let mut c: [u32; LANES] = std::array::from_fn(|q| if q < nl { 0 } else { ku });
            let mut hit_inf = false;
            for t in 0..ds.len() {
                let d = ds[t];
                if !d.is_finite() {
                    hit_inf = true;
                    break;
                }
                let j = is[t];
                let mut done = true;
                for q in 0..LANES {
                    let w = rows[q][j].max(0) as u32;
                    let take = w.min(ku - c[q]);
                    acc[q] += take as f64 * d;
                    c[q] += take;
                    done &= c[q] == ku;
                }
                if done {
                    break;
                }
            }
            for q in 0..nl {
                let full = c[q] == ku;
                out[(b0 + q) * n + r] = if full { acc[q] / k as f64 } else { f64::NAN };
                redo[r] |= !full && !hit_inf;
            }
        }
        b0 += nl;
    }
    if l1 < l {
        for r in 0..n {
            if redo[r] {
                let (mut ds, mut is) = (Vec::with_capacity(l), Vec::with_capacity(l));
                prefix(&s[r * m..(r + 1) * m], xyq[2 * r], xyq[2 * r + 1], xyr, r2, l, &mut heap, &mut ds, &mut is);
                for b in 0..n_boot {
                    out[b * n + r] = walk(&ds, &is, &mult[b * m..(b + 1) * m], k).0;
                }
            }
        }
    }
}

/// Per-cell interval shifts for every (variant, aggregation) combination.
///
/// `mg`: (n_boot*n) f64 bootstrap m_good; `mb`: (n_terms, n_boot*n) f64
/// bootstrap m_bad in TERMS order (conv, adj, niaps; only the terms the
/// model has); `point`: (n_combo, n) f32 point scores; `combo_terms`:
/// (n_combo, n_terms) u8 = 1 where the term is in the combination;
/// `combo_agg`: (n_combo) u8, 0 mean, 1 min, 2 harm; `out`: (n_combo, 2) f64
/// = 2.5 / 97.5 % 'linear' quantiles of the finite boot - point values, NaN
/// if none. Arithmetic as scorer.ratios / scorer.combine / numpy:
/// ratio = mb / ((mg + mb) + eps); mean = (((r0 + r1) + r2) / n_t);
/// harm = n_t / ((1/max(r0, eps) + 1/max(r1, eps)) + ...); min = NaN-propagating min.
///
/// # Safety
/// Pointers must cover the stated shapes.
#[no_mangle]
pub unsafe extern "C" fn oldfield_cell_shifts(
    mg: *const f64,
    mb: *const f64,
    n_terms: usize,
    n_boot: usize,
    n: usize,
    point: *const f32,
    combo_terms: *const u8,
    combo_agg: *const u8,
    n_combo: usize,
    eps: f64,
    out: *mut f64,
) -> i32 {
    if n_combo == 0 {
        return 0;
    }
    if mg.is_null() || mb.is_null() || point.is_null() || combo_terms.is_null() || combo_agg.is_null()
        || out.is_null() || n_terms == 0 || n_terms > 3
    {
        return 1;
    }
    let bn = match n_boot.checked_mul(n) {
        Some(v) => v,
        None => return 3,
    };
    let mg = slice_or_empty(mg, bn);
    let mb = slice_or_empty(mb, n_terms * bn);
    let point = slice_or_empty(point, n_combo * n);
    let ct = slice_or_empty(combo_terms, n_combo * n_terms);
    let ca = slice_or_empty(combo_agg, n_combo);
    let out = slice_or_empty_mut(out, 2 * n_combo);
    // per-term ratios once
    let mut ratio = vec![0.0f64; n_terms * bn];
    for t in 0..n_terms {
        for i in 0..bn {
            let b = mb[t * bn + i];
            ratio[t * bn + i] = b / (mg[i] + b + eps);
        }
    }
    let mut vals: Vec<f64> = Vec::with_capacity(bn);
    for c in 0..n_combo {
        let terms: Vec<usize> = (0..n_terms).filter(|&t| ct[c * n_terms + t] != 0).collect();
        let nt = terms.len() as f64;
        vals.clear();
        for i in 0..bn {
            let col = i % n;
            let v = match ca[c] {
                0 => {
                    let mut acc = ratio[terms[0] * bn + i];
                    for &t in &terms[1..] {
                        acc += ratio[t * bn + i];
                    }
                    acc / nt
                }
                1 => {
                    let mut acc = ratio[terms[0] * bn + i];
                    for &t in &terms[1..] {
                        let x = ratio[t * bn + i];
                        // np.minimum: NaN wins
                        acc = if acc.is_nan() || x.is_nan() { f64::NAN } else if x < acc { x } else { acc };
                    }
                    acc
                }
                _ => {
                    let inv = |x: f64| 1.0 / (if x.is_nan() { x } else if x > eps { x } else { eps });
                    let mut acc = inv(ratio[terms[0] * bn + i]);
                    for &t in &terms[1..] {
                        acc += inv(ratio[t * bn + i]);
                    }
                    nt / acc
                }
            };
            let d = v - point[c * n + col] as f64;
            if d.is_finite() {
                vals.push(d);
            }
        }
        out[2 * c] = quantile_linear(&mut vals, 0.025);
        out[2 * c + 1] = quantile_linear(&mut vals, 0.975);
    }
    0
}

/// k-NN mean with the 3 km exclusion: scorer.knn_mean after its BLAS product.
/// `s`: (n, m) f32 = Zq @ ascontiguousarray(Zr.T); out[r] = mean of 1 - g over
/// the k largest g among references farther than `excl` from probe r (summed
/// in descending-g order in f64, cast to f32: the numba `topk_mean_rows`
/// loop), NaN when fewer than k remain. Same as masking the excluded g to -2
/// and running `topk_mean_rows`, as scorer.knn_mean does.
///
/// # Safety
/// Pointers must cover the stated shapes.
#[no_mangle]
pub unsafe extern "C" fn oldfield_excl_topk(
    s: *const f32,
    n: usize,
    m: usize,
    xyq: *const f64,
    xyr: *const f64,
    excl: f64,
    k: usize,
    out: *mut f32,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if k == 0 || s.is_null() || xyq.is_null() || xyr.is_null() || out.is_null() {
        return 1;
    }
    let nm = match n.checked_mul(m) {
        Some(v) => v,
        None => return 3,
    };
    let s = slice_or_empty(s, nm);
    let xyq = slice_or_empty(xyq, 2 * n);
    let xyr = slice_or_empty(xyr, 2 * m);
    let out = slice_or_empty_mut(out, n);
    let r2 = excl * excl;
    // Threads only pay for big blocks (a 1 km cell of 30 m pixels against a large local pool).
    let workers = if nm >= PAR_MIN { crate::n_workers(0, n) } else { 1 };
    let chunk = n.div_ceil(workers);
    std::thread::scope(|sc| {
        for (ci, oc) in out.chunks_mut(chunk).enumerate() {
            let r0 = ci * chunk;
            let mut job = move || excl_topk_rows(s, m, xyq, xyr, r2, k, r0, oc);
            if workers == 1 { job() } else { sc.spawn(job); }
        }
    });
    0
}

const PAR_MIN: usize = 1 << 20;

#[allow(clippy::too_many_arguments)]
fn excl_topk_rows(s: &[f32], m: usize, xyq: &[f64], xyr: &[f64], r2: f64, k: usize, r0: usize, out: &mut [f32]) {
    let mut buf = vec![f32::NEG_INFINITY; k];
    for (o, r) in out.iter_mut().zip(r0..) {
        buf.fill(f32::NEG_INFINITY);
        let (qx, qy) = (xyq[2 * r], xyq[2 * r + 1]);
        let row = &s[r * m..(r + 1) * m];
        let mut kept = 0usize;
        for j in 0..m {
            let dx = qx - xyr[2 * j];
            let dy = qy - xyr[2 * j + 1];
            if dx * dx + dy * dy <= r2 {
                continue;
            }
            kept += 1;
            let v = row[j];
            if v > buf[k - 1] {
                let mut p = k - 1;
                while p > 0 && buf[p - 1] < v {
                    buf[p] = buf[p - 1];
                    p -= 1;
                }
                buf[p] = v;
            }
        }
        *o = if kept < k {
            f32::NAN
        } else {
            let mut acc = 0.0f64;
            for &b in buf.iter() {
                acc += (1.0f32 - b) as f64;
            }
            (acc / k as f64) as f32
        };
    }
}
