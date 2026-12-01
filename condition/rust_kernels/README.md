# rust_kernels — Rust inner loops for `condition.score`

Built entirely from a user-level pixi environment: no admin, no Visual Studio.

```
pixi run build   # cargo build --release, copies condition_rs.dll into python/condition_rs/
pixi run test    # bit-identical checks against the numpy reference
pixi run bench
pixi shell       # cargo / rustc / rust-analyzer on PATH, correctly configured
```

Use from any environment (only numpy is needed on the Python side; the DLL
imports nothing but Windows system DLLs):

```python
sys.path.insert(0, "<...>/pipeline/rust_kernels/python")
import condition_rs
condition_rs.topk_mean_rows(g, k)   # same result, bit for bit, as condition._kernels

# Fused PCG64 draw + boot_prefix walk for condition.score._boot_knn_mean.
# Mutates rng.bit_generator.state in place, exactly as the two-step
# `idx = rng.integers(...); _kernels.boot_prefix(idx, ...)` path would.
out, ok, idx_bad = condition_rs.boot_prefix_pcg64(rng, n_boot, c, remap, Lr, V, k, n_ids)
if not ok.all():
    out[~ok] = _boot_exact(table, idx_bad, k)   # idx_bad == the old path's idx[~ok]
```

## Constraints on this machine, and what they force

| Constraint | Consequence |
|---|---|
| No MSVC Build Tools, no admin | Target `x86_64-pc-windows-gnu`; link with the `rust-lld` inside the pixi `rust` package against mingw-w64 import libs from `gcc_win-64` (`.cargo/config.toml`). |
| Defender ASR rule `01443614-…` ("block executables unless they meet a prevalence, age or trusted-list criterion") stops freshly built **.exe** files starting | No gcc (itself blocked), no `cargo run`, no `cargo test` binaries, and no crate with a `build.rs` — which rules out **PyO3/maturin**, rayon, etc. |
| Freshly built **.dll** files load fine | Kernels are a dependency-free `cdylib` with `extern "C"` functions, called via ctypes. Parallelism uses `std::thread::scope`. Tests are written in Python (pytest). |

If IT adds an ASR exclusion for a dev folder, PyO3 + maturin (and crates
like rayon/ndarray) become an option; nothing else here would need to change.

## Adding a kernel

1. `#[no_mangle] pub unsafe extern "C" fn name(ptr: *const f32, n: usize, ..., out: *mut f32) -> i32` in `src/lib.rs`
   (C-contiguous arrays as pointer + shape; return 0 on success).
2. Declare `argtypes`/`restype` and a thin numpy wrapper in `python/condition_rs/__init__.py`.
3. Pin it against the existing numpy/numba result in `tests/`.

## Measured (20 000 × 2 000 float32, k = 32, this laptop)

| | time |
|---|---|
| numpy (sort) | 0.199 s |
| Rust, 1 thread | 0.091 s |
| numba `parallel=True` (`condition._kernels`) | 0.0147 s |
| Rust, all cores | 0.0148 s |

For loops that numba already compiles, Rust is at parity; the gains are in
code numba cannot compile well (Python objects, dicts, strings, recursion,
branchy per-stand logic) or in removing numba's JIT warm-up.

## `boot_prefix_pcg64`: fused PCG64 draw + bootstrap prefix walk

`condition.score._boot_knn_mean` draws `idx = rng.integers(0, c, size=(n_boot,
c), dtype=np.int32)` (numpy's PCG64 bit generator + Lemire's rejection
method), then walks a small candidate prefix in numba (`_kernels.boot_prefix`)
to get each draw's kNN mean without ever partitioning the full resampled
pool. On captured real inputs the `rng.integers` call alone was ~80% of the
bootstrap's time. `boot_prefix_pcg64` reimplements PCG64 + Lemire in Rust
(`src/pcg64.rs`) and fuses it with the prefix walk (`boot_prefix_pcg64` in
`src/lib.rs`): the `(n_boot, c)` draw is never materialised, and the
generator is advanced to bit-for-bit the same final
`rng.bit_generator.state` the two-step numpy path would leave it in.

Verified bit-identical (`tests/test_pcg64.py`, run with the geo python for
the numba-dependent cases):
- the raw draw stream vs `rng.integers(0, c, size=n, dtype=np.int32)` --
  many seeds, `c` in `{1, 2, 3, 32, 1323, 2045, 2**31-1}`, sizes including 0,
  1 and odd counts, and generator states primed into `has_uint32 == 1`;
- `c == 1` consumes no random state at all (matches numpy: `rng == 0` in
  `random_bounded_uint32_fill` never calls `next_uint32`);
- the fused kernel's `(out, ok, idx_bad)` vs numba `boot_prefix`'s `(out,
  ok)` + `idx[~ok]`, on the exact `(remap, Lr, V, k, n_ids)`
  `condition.score._boot_knn_mean` builds (captured via monkeypatch, not
  duplicated), on synthetic tables built to exercise both the `ok` and
  not-`ok` (prefix-fallback) branches, and on a sample of the 432 real
  captured `_boot_knn_mean` calls in `bench/kernels.pkl`;
- the final `rng.bit_generator.state` in every case above.

`tests/bench_pcg64.py` runs this same comparison over all 432 real captured
calls (`bench/kernels.pkl`) and times path (a) `rng.integers` + numba
`boot_prefix` (via `_kernels.use_serial()`, matching production where the
outer per-stand loop already parallelises) against path (b) the fused Rust
kernel, both built into a `boot_knn_mean_fused` helper mirroring
`_boot_knn_mean`'s own candidate-selection code:

| | total, 432 calls |
|---|---|
| (a) `rng.integers` + numba `boot_prefix` (serial) | 2.9 – 6.9 s |
| (b) fused Rust (`boot_prefix_pcg64`) | 2.7 – 6.4 s |

0/432 mismatching outputs, 0/432 mismatching final rng state, across three
repeated runs. Absolute times vary run to run (2 – 3x) on this laptop under
background load; the ratio was consistently **(a)/(b) ≈ 1.06 – 1.09** in
every run. That's a real but modest win, not the large one the isolated
"`rng.integers` is 80% of the time" measurement suggested -- because on this
14-core machine, numba's *parallel* `boot_prefix` is fast enough on its own
that the honest comparison is against the *serial* build
(`_kernels.use_serial()`, what production actually uses once the outer loop
is already parallel across stands): serial numba's remap-lookup + prefix
walk is itself well under a millisecond even on the largest captured table
(c=2045, n_boot=2000), so there's less slack in that half for a
single-threaded Rust replacement to win back. Where the Rust kernel does
win outright is the draw itself: `pcg64_integers_u32` alone generates the
same stream as `rng.integers` in roughly 55-60% of numpy's time (~1.2 ns/draw
vs ~2.0-2.7 ns/draw on the biggest captured table) -- the net gain is smaller
than that because the fused kernel also re-does the remap/prefix-walk work
serially that numba was already doing cheaply.

**Numpy-version-specific assumptions** (verified against numpy 2.4.6 source:
`numpy/random/src/pcg64/pcg64.h`, `numpy/random/src/distributions/distributions.c`,
`numpy/random/_bounded_integers.pyx.in`, `numpy/random/_generator.pyx`):
- Bit generator is `PCG64` (not `PCG64DXSM`); `state` is the classic
  XSL-RR output on an advance-then-output 128-bit LCG.
- `Generator.integers` hard-codes `_masked = False`, so it always takes the
  unmasked Lemire path, never RandomState's masked/rejection path.
- Only the `low = 0` case is implemented (`off` is not modelled) -- true for
  every `_boot_knn_mean` call site (`rng.integers(0, c, ...)`).
- Only the `dtype=np.int32` call shape is exercised; with that dtype, `high`
  (`c`) can be at most `2**31`, so the `rng == 0xFFFFFFFF` Lemire special
  case (relevant to the general `uint32` routine) is unreachable here and
  untested, though implemented for parity with `distributions.c`.
- `.cargo/config.toml` deliberately does **not** pass `-C target-cpu=native`:
  an earlier version of this crate did, which gave a further ~10-15% on the
  fused kernel, but it makes the `.dll` host-CPU-specific -- a build done on
  one machine could hit an illegal-instruction fault if copied to (or just
  run under a hypervisor/CI image reporting a different CPU than) another
  machine with an older or different CPU. Since the `.dll` is small and
  cheap to rebuild (`pixi run build`), correctness/portability wins over that
  last increment of speed; rebuild locally rather than copying the `.dll`
  across machines regardless.

## Old-field interval kernels (`src/oldfield.rs`, used by `workflow/scoring/score_oldfields.py`)

The per-1 km-cell bootstrap intervals of the old-field scoring. Bit-identical to the numpy / numba path
(`DOR_RUST=0`), pinned by `tests/test_oldfield.py` and checked on real shards and the national sample.

| kernel | replaces |
|---|---|
| `oldfield_boot_prefix` | `sorted_dists` (3 km exclusion, the 400 nearest, sorted) + numba `boot_topk` |
| `oldfield_boot_prefix_rng` | the same, with `multiplicities(m, rng)` drawn inside (PCG64 + numpy's buffered Lemire) |
| `oldfield_excl_topk` | `scorer.knn_mean` after its BLAS product, without k-d trees |
| `oldfield_cell_shifts` | `scorer.ratios` + `combine` for every (variant, aggregation) + the 2.5 / 97.5 % quantiles |

The BLAS products stay in Python: sgemm rounding depends on the blocking (row batch size), so moving
or batching them would change the last bit. What made the kernels fast: the 3 km test only for references
that can enter the nearest-128 prefix (bounded heap for pools >= 2048, select below), a 128-long first
prefix with a full-400 retry only when a draw runs off it, and the bootstrap walk done 8 draws at a time
without branches (a finished draw adds 0 * d, which leaves its sum's bits unchanged).
Threads did not pay: `std::thread::scope` spawns new OS threads per call, which costs more than the
0.1-0.5 ms of work in one cell, both inside a kernel and across the four pools of a cell.

Measured 2026-10-19, idle laptop, numpy/numba path -> Rust path (score_group, same outputs):
150k px of a dense shard 14.4 s -> 10.4 s; national-sample points of one bioregion 9-13 s -> 4.4-6.2 s.
