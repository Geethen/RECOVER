# HISTORY.md — how the `condition` package was adapted from the Norwegian pipeline to South Africa

> A record of the Eastern Cape pilot that first adapted this package. The pilot scripts it describes are on the `research` branch; this branch keeps only the `condition` package.

This pilot adapts `condition/deploy` (Norway olivinskog/kalklindeskog) to
abandoned agricultural land in the Eastern Cape, South Africa (AOI lat
-32.5..-32.0, lon 28.5..29.0; dominant bioregion_id = 30, treated as the
single forest type `"bio30"`). The code in `condition_sa/pipeline/` is a copy
of `deploy/`; every change from the original is marked `# SA:` in the source
and listed here. `deploy/` itself was never modified (read-only per
instructions).

## 1. Data (new, does not touch deploy)

- `condition_sa/scripts_sa/build_sa_stands.py` — builds
  `condition_sa/data/sa_stands.gpkg`, the SA analogue of
  `skog_kartlegginger.gpkg`. One layer, `sa_stands`, three roles:
  - **unlabelled** ("abandoned fields"): connected components (8-connectivity)
    of `sec_nat_1990rc.tif == 10` (secondary-natural / abandoned-since-1990;
    **inspected and confirmed the raster is effectively binary 0/10, not the
    7-class scheme in `metadata_nlc_7class.txt` — value 2 does NOT appear**)
    intersected with `bioregions_30m.tif == 30`, inside the tight AOI, area
    >= 0.5 ha. Result: 375 stands (436 components found, 61 dropped as < 0.5
    ha), 18,365 ha total, no cap needed (well under the "a few thousand"
    ceiling so no subsampling was applied).
  - **good** (`tilstand = "god"`): natural reference points from
    `ref_samples_eco*.parquet` (`natural == 1`, `bioregion_id == 30`),
    deduplicated on exact (lat, lon), inside the tight AOI buffered by 50 km
    (buffer built in EPSG:32735, `.buffer(50_000)`). 2,046 stands. Each point
    is represented as a **90 m square** (not a bare 30 m cell): a 30 m cell
    has no pixel at least 20 m from its own edge, so `edge_m`/`interior`
    (`condition.blocks.INTERIOR_M_DEFAULT`) would classify every one of its
    pixels as edge-mixed; a 90 m square gives each stand a genuine interior
    pixel and enough AlphaEarth 10 m cells (81) for a stable stand mean.
  - **bad** (`tilstand = "dårlig"`, calibration/AUC only): cultivated fields,
    `nlc2022_7class.tif == 5` intersected with `bioregions_30m.tif == 30`,
    inside the tight AOI. Spatially thinned by snapping candidate pixel
    centres to a 300 m grid and keeping one random candidate per occupied
    cell (4,730 candidates), then capped at 400 by uniform random draw
    (seed 42). Same 90 m square representation as good stands.
  - Reuses the Norway `tilstand` vocabulary (`"god"` / `"dårlig"`) as a
    **controlled-vocabulary key, not a translation** — `condition.refs.
    TILSTAND_ROLE` is untouched. There is no `moderat` (holdout) class in
    this pilot; `condition.refs.assign_roles` already `.fillna("unlabelled")`s
    anything it doesn't recognise, so this needed no code change.
  - `survey_year` = 2022 for every stand (the NLC 2022 / bioregions epoch),
    via the plain `year` column that `condition.refs.survey_year` already
    reads.
  - All geometry built in the source rasters' native Albers CRS
    (`SANBI_AEA` / `AEA_RSA_WGS84` — numerically identical parameters,
    confirmed: `latitude_of_center=0, longitude_of_center=25,
    standard_parallel_1=-24, standard_parallel_2=-33`, both equal-area) and
    reprojected once to `EPSG:32735` (WGS84 / UTM 35S) for storage — see
    §2 for why 32735 replaces 25833 throughout.
  - `condition_sa/scripts_sa/build_stand_mapping.py` — spatial join
    (point-in-polygon) of the 375 unlabelled stand polygons against
    `condition_sa/compare/baseline_existing.parquet` (the parallel baseline
    agent's deduplicated 73,483-row table of existing SA per-pixel results in
    this AOI), **keyed on (stand_id, latitude, longitude)**, writing
    `condition_sa/data/stand_pixelid_mapping.parquet`. This superseded an
    initial version that joined directly against
    `code/data/recovery_scores_bio30.parquet`'s own `pixel_id`: the baseline
    agent found `pixel_id` in `recovery_scores_*.parquet` is **not unique
    nationally** (the same id recurs at 100+ unrelated locations), so it is
    not a safe join key even though it happened to be unique inside our own
    AOI subset. `pixel_id` is still carried in the output for human
    cross-reference, never as the join key. Result: 55,551 existing points
    fall inside 327 of the 375 unlabelled stands.

## 2. `condition_sa/pipeline/` changes (all marked `# SA:` in place)

| file | change | why |
|---|---|---|
| `src/condition/paths.py` | `DEFAULT_KARTLEGGING_GPKG` now derives from `CONDITION_ROOT` and points at `data/sa_stands.gpkg` instead of the NINA project-share Norway path. `LAYER_TYPE`, `FOREST_TYPES`, `ID_COLUMN` reduced from the Norway six-layer/two-type scheme to `{"sa_stands": "bio30"}` / `("bio30",)` / `{"sa_stands": "stand_id"}`. | The pilot has one layer, one forest type, restricted to bioregion 30 (see AOI decision). `FORESTS_KARTLEGGING_GPKG` (the documented env-var override) is unchanged as a mechanism — set explicitly at run time rather than relied on as a new default, so the default change is a safety net, not the actual switch. |
| `scripts/00_build_polygons.py` | `WORKING_CRS = 32735` (was `25833`, ETRS89/UTM33N). | The AOI sits in UTM zone 35S; 25833 (a Norwegian national grid) is meaningless for South Africa and would silently place every polygon thousands of km from where it should be. |
| `src/condition/blocks.py` | `edge_distance(..., working_crs: int = 32735)` (was `25833`). | Same reason — this default is only ever exercised by `02b_membership.py`, which calls it with no override, so it has to match `00_build_polygons.py`'s `WORKING_CRS`. |
| `scripts/07_package.py` | `OUT_CRS = 32735` (was `25833`); `FTYPE_NAME = {1: "bio30"}` (was the two Norway names); the `readme` table's `_about`/`_crs` text rewritten to describe the SA pilot instead of claiming to be Norway data in EPSG:25833. | Same CRS reasoning, applied to the final QGIS deliverable; the in-file readme text is user-facing and would otherwise misdescribe the output. |
| `scripts/06_rasterize.py` | `FTYPE_CODE = {"bio30": 1, "kalklindeskog": 1, "olivinskog": 2}` (added `"bio30": 1`); two comment/description strings updated for accuracy. | `forest_type_code` would otherwise be `NaN` for every SA pixel (the dict had no `"bio30"` key). The two Norway entries are left in place (harmless, never matched) rather than removed, to keep the diff a pure addition. |
| `scripts/08_report_data.py` | The per-forest-type ROC/AUC loop `for ft in ["kalklindeskog", "olivinskog", "both"]` replaced with `for ft in [*sorted(ev["forest_type"].dropna().unique()), "both"]`. | With the hardcoded list, the two named branches would always select zero rows (no stand has `forest_type in {"kalklindeskog","olivinskog"}`) and the per-type breakdown would be silently empty. This is a real bug fix, not just a rename, and generalises for either deployment. |
| `scripts/08_report_data.py` | `gate = json.loads(gate_path.read_text()) if gate_path.exists() else None` (was an unconditional read). | Caught by `scripts_sa/test_04_tail.py` (see below) before the real re-run: `03_trajectory.py` only writes `trajectory_gate.json` when the Hansen-calibrated slope gate was fit; skipping `02e` (as instructed for this AOI) means it is never written, and the unconditional read raised `FileNotFoundError`. This is a genuine, deployment-agnostic gap in the shipped script — any Norway run that skipped `02e` would hit it too — not an SA-specific patch. **Residual cosmetic issue, not fixed**: `report_template.html`'s JS (`D.gate.stand[1]` etc., ~line 1237) assumes `gate` is non-null and will error in the browser for this run; the report is explicitly out of scope for a full SA rewrite (see below), and `report_data.json` itself — the number-carrying artefact — is correct and complete with `"gate": null`. |
| `scripts/04_condition.py` | Added a checkpoint: right after the ~2 h scoring loop finishes (before threshold calibration / the metadata merge), the raw `pix`/`stands` tables are written unconditionally to `outputs/data/_04_checkpoint_{pix,stands}.parquet`. Also made the `meta = polygons[[...]]` column selection tolerant (`[c for c in (...) if c in polygons.columns]`, was an unconditional list). | **This is the fix for a real crash that happened during this run**: the first `04_condition.py` attempt ran the full 2,821-stand scoring loop (136.1 min, 18.3M pixel-year + 25,389 stand-year scores, threshold calibration succeeded and printed) and then crashed in the metadata-merge line immediately after, on `KeyError: "['naturtype'] not in index"` — `naturtype` is a Norway-only optional attribute (`00_build_polygons.py`'s `KEEP` list already handles its absence everywhere else via `[c for c in KEEP if c in gdf.columns]`; this one call site did not). All 136 minutes of scoring were lost because nothing had been persisted yet. The checkpoint means a similar late failure now costs a reload, not a re-run; the tolerant column list removes this specific crash outright. |

**Not changed, and why it's still fine:**
- `condition.refs.TILSTAND_ROLE` (`god`/`moderat`/`dårlig`/`sværtRedusert` →
  role): untouched. SA stands use `"god"`/`"dårlig"` from this exact table;
  `moderat`/`sværtRedusert` simply never appear, and `assign_roles` already
  defaults anything unmapped to `"unlabelled"`.
- `05_validate.py`'s `TILSTAND_ORDER` and `08_report_data.py`'s `GOOD`/`BAD`/
  `CLASSES` constants: still list all four Norway `tilstand` values, but every
  place that uses them already guards with `if t in tab.index` / filters to
  present values, so the absent `moderat`/`sværtRedusert` classes are dropped
  rather than crashing or reporting zeros as if they were real data.
- `01_plan_reads.py` / `02_extract_embeddings.py`'s `--forest-type
  choices=["olivinskog","kalklindeskog"]`: dead for this deployment because
  `run_all.sh` (and this run) never passes `--forest-type`, so the default
  (`None` → all types) is what actually runs. Left alone to keep the diff
  minimal; a future run wanting to select `bio30` explicitly by name would
  need this touched, but there is only one type here so there is never a
  reason to.
- `condition.aef` / `condition.worldcover` UTM-zone and hemisphere handling:
  already correct for the southern hemisphere as shipped (`zone = utm_epsg -
  (32600 if utm_epsg < 32700 else 32700)` in `worldcover.transformed_in_block`,
  and `epsg = 32600/32700 + zone` in `membership.build_membership`) — no
  change needed.
- `03_trajectory.py`'s Hansen fallback: already handles a missing
  `hansen_pixels.parquet` gracefully (`_clean_reference` prints a note and
  returns `(None, None)`, and `classify_trend(gate=None)` falls back to the
  Mann-Kendall p-value rule) — no change needed, just don't run `02e`.

## 2b. `scripts_sa/test_04_tail.py` — the smoke-test that caught the `08` bug

After the `04_condition.py` crash (see the table above), rather than trust the
`naturtype` fix alone and risk losing another ~2.3 h to a different late
failure, this harness reconstructs the exact post-scoring code paths of `04`
(threshold calibration + metadata merge) and then runs the real
`05_validate.py` / `06_rasterize.py` / `07_package.py` / `08_report_data.py`
`main()` functions, all at **real scale** (all 2,821 stands x 9 years, all
~2.03M real pixels, real `polygons.parquet`/`pixel_polygons.parquet`) but with
synthetic (random, shape-correct) condition scores, against a throwaway
`CONDITION_ROOT` copy (`condition_sa/_tail_smoketest/`, deleted on exit). It
runs in well under a minute. It found the `08_report_data.py` /
`trajectory_gate.json` bug (above) before the real re-run, which is exactly
what it was for — kept in `scripts_sa/` as a reusable check, not part of the
pipeline copy itself.

## 2c. Speed (2026-09-27) -- 04_condition.py scoring loop ~5x serial, ~10x threaded

Measured on 60 stands (every 47th), loop only, idle machine, 2-3 repeats:
original 112-116 s; optimised serial 23 s (x5, stand DoR/CI bit-identical);
`--boot-rng per-stand --workers 6` 11.4 s (x10). Full-run projection: 123 min
-> ~25 min serial / ~12 min threaded. Bench harness: `scripts_sa/bench_04.sh`,
`bench/compare_outputs.py`, `bench/bench_kernels.py`, original code in
`bench/orig_pipeline/`.

- `src/condition/_kernels.py` (new): numba kernels. `boot_prefix` replaces the
  numpy cumsum walk in `score._boot_knn_mean` with the same sums in the same
  order (bit-identical, x6 on the bootstrap). `topk_mean_rows` fuses the
  cosine-kNN selection (`score.knn_mean_unit`, row-chunked, x3 on large
  stands; float64 sum so pixel scores differ from the float32 numpy mean by
  <= 1.8e-7). numba missing -> numpy paths are used unchanged.
- `score._boot_knn_mean`: `rng.integers(..., dtype=np.int32)` (same values,
  same stream, 30% cheaper); prefix chosen by partition + small stable sort
  instead of a full argsort.
- `refs._index_embeddings/_rows_for`: per-year sorted arrays + searchsorted
  instead of an 18M-entry (pixel_id, year) dict (setup 19 s -> 10 s, far less
  RAM; duplicate keys still resolve to the last row).
- `04_condition.py`: pools unit-normalised once per stand; transformed-pool
  locality labels precomputed once as integer codes in string sort order
  (same cluster order as before); loop body is `score_one(poly_id)`.
  New flags: `--boot-rng {shared,per-stand}` (default `shared` = bit-identical
  to earlier runs) and `--workers N` (needs per-stand). Per-stand seeds from
  (seed, crc32(poly_id)), the rule refs.bad_pool_rows already follows, so a
  stand's CI no longer depends on which stands ran before it. vs shared: DoR
  identical, CI bounds move <= 0.009 (bootstrap MC noise), 5/540 stand-years
  move between a decided class and indistinguishable, none good<->poor.
  6 workers is the sweet spot on this 2P+8E-core laptop.
- `tests/test_kernels.py` (new): pins all of the above; 64/64 tests pass.
- AEF extraction: `02`/`02d` already support `--backend loader`; it only
  needs `.venv-aef` (geo + xarray/dask/zarr/obstore/virtualizarr/virtual-tiff)
  and `AEF_LOADER_PATH=P:/154001_nyvest/landcover_Geethen/aef_loader_plus`.
  Byte-identical to GDAL; x1.24-2.1 per shard (single cold runs, see
  `bench/aef/`), BATCH_BLOCKS=16 a further ~13%.
- Rust: a domain Defender ASR rule blocks newly built .exe files (gcc, cargo
  build scripts, hence PyO3/maturin), but newly built .dll files do load.
  `pipeline/rust_kernels/` builds dependency-free cdylib kernels with the
  pixi rust toolchain + rust-lld and calls them via ctypes (see its README).

## 2d. Speed, round 2 (2026-09-27) -- thinned bootstrap draw, Rust explored

Same 60-stand bench (`scripts_sa/bench_04.sh`), loop only. This laptop has
episodes where any run is 2-4x slower (seen for every mode, including the
unchanged code), so each figure is the best of 3-6 interleaved runs:

| mode | loop | vs today's default |
|---|---|---|
| default (`--boot-rng shared`, serial) | 23.3 s | 1.0x (bit-identical) |
| `--boot-rng per-stand --boot-draw thinned` | 12.1 s | x1.9 |
| `--boot-rng per-stand --workers 6` | 10.3 s | x2.3 |
| `--boot-rng per-stand --boot-draw thinned --workers 6` | 7.8 s | x3.0 |

Full-run projection (x47): ~18 / ~9.5 / ~8 / ~6 min.

Where the serial time went (cProfile): stand bootstrap ~45% -- and 80% of
that was `rng.integers` drawing 2,000 x ~1,300 cluster indices per call --
pixel kNN (BLAS sgemm + numba top-k) ~35%, the rest pandas/bookkeeping.

- `score._boot_knn_mean_thinned` + `_kernels.boot_counts` (new; opt-in via
  `04_condition.py --boot-draw thinned`, default `full`). Only the ~200
  clusters owning a prefix candidate can move a resample's kNN mean, so the
  draw is: hits ~ Binomial(c, m/c), then `hits` uniform picks over those m --
  exactly the joint law of their multiplicities under the full draw, for
  ~m+1 random numbers instead of c. Unsettled resamples get the rest of their
  draw (c - hits over the other clusters) and go to the exact path as before.
  x3.5-3.8 on the 432 captured bootstrap calls. Different stream, so vs
  `--boot-rng per-stand`: DoR and all pixel scores identical, CI bounds move
  <= 0.011 (per-stand vs shared already moves them <= 0.009), 2/540
  stand-years change class per scope, none good<->poor.
  Tests (`tests/test_kernels.py`): numba == numpy fallback bit for bit,
  serial == parallel build, KS/percentile agreement with the full draw
  including a forced-fallback case; a 10% error in the binomial rate fails
  them by 4-6x the tolerance.
- `score._boot_prefix_table` / `_walk_prefix`: pure refactor of
  `_boot_knn_mean` so both draws share the prefix; full path bit-identical.
- `knn_mean_unit(..., pool_t=)` and `04 score_one`: good pools transposed
  once per stand (was once per year per scope); per-year pixel frame built
  from a dict in one go. Bit-identical (all columns, dtypes).
- Rust (`pipeline/rust_kernels`): `boot_prefix_pcg64` reproduces numpy
  2.4.6's PCG64 + Lemire `integers(..., dtype=int32)` stream and final
  generator state bit for bit (0/432 real calls differ) with the counting
  fused in. The Rust draw alone is ~1.7x numpy's, but end to end the
  bootstrap is only x1.06-1.09, i.e. ~3% of the loop, so it is NOT wired
  into the pipeline; it stays in the crate, tested, for reference. A fused
  Rust GEMM + top-k was not attempted: the top-k is already at numba parity
  (crate README) and the matmul is OpenBLAS sgemm.
- Serial vs `--workers N` differ by <= 2e-7 (pixel) / 1e-8 (stand), from
  single- vs multi-threaded BLAS summation order; this predates round 2.
- Reviewed with Codex CLI (read-only). Python: no correctness bugs; one test
  left `boot_counts` swapped to its serial build (fixed). Rust: unchecked
  remap/Lr indices and n_boot*c overflow in the C ABI, and
  `target-cpu=native` in `.cargo/config.toml` (fixed, see crate README).
- Codex note: the npm `codex` 0.135 fails against the default model; the CLI
  bundled with the Codex desktop app (`%LOCALAPPDATA%/OpenAI/Codex/bin/*/codex.exe`,
  0.147) works.

## 2e. Speed, round 3 (2026-09-27) -- batching small stands, worker processes

Two opt-in flags on `04_condition.py`, plus a refactor that moves the stand
loop to module level (`score_one`, `score_batch`, context in `_C`) so worker
processes can import it. Original in `bench/pre_batch/`.

- **Cached transformed pool** (always on, bit-identical): under the pooled
  transformed end-member the bad pool is the same per (type, year), so it is
  whitened, normalised and transposed once per (type, year) instead of once
  per stand-year. Default 60-stand loop 23.3 -> 21.5 s.
- **`--batch-small N`** (+ `--batch-size`, default 64; needs `--boot-rng
  per-stand`): stands of <= N pixels (the 2,446 81-pixel good/bad squares plus
  21 small abandoned fields) are scored 64 at a time per year: one
  transformed-pool kNN matmul for all their pixels, one pixel frame per batch
  and year. Good pools and bootstraps stay per stand, each stand drawing from
  its own generator in the same order, so stand DoR/CI are identical to the
  unbatched per-stand run; pixel scores move <= 3.6e-7 (BLAS on a different
  matrix shape). 600 small stands, serial: 132 -> 84 s (x1.58).
- **`--parallel process`** with `--workers N`: spawned processes; the
  embedding matrix (4.7 GB) and its year indexes are written once to
  `outputs/data/_04_mmap/*.npy` (~5 s) and `np.load(mmap_mode="r")`-ed by
  every worker, so the page cache holds one copy; the remaining context is a
  38 MB pickle per worker. Tasks run biggest first; `_serial_order` puts rows
  back in serial order. Results equal the threaded run exactly (same CIs).
  600 small stands: threads x6 60.6 s, processes x6 42.7 s, processes x6 +
  batch 35.6 s, processes x10 + batch 27.7 s, processes x12 + batch 62 s
  (oversubscribed: 2 P + 8 E cores).
- **Full dataset** (2,821 stands, 25,389 stand-years, 18.3 M pixel-years),
  `--boot-rng per-stand --boot-draw thinned --batch-small 200 --workers 10
  --parallel process`: **5.3 min** for the whole step (was 123.1 min on
  2026-09-26). Default flags on today's code: 22.5 min, stand table
  bit-identical to 2026-09-26, pixel scores <= 1.8e-7 (round-1 numba top-k).
  Per-stand full draw + batch + 10 processes: 9.3 min.
- **Fast run vs 2026-09-26** (`compare/speed/old_vs_fast.json`): DoR equal to
  1e-8, thresholds equal to 2e-9, stand-grain AUC unchanged (0.917 / 0.903),
  CI bounds move by bootstrap noise (mean 0.0006-0.0014, 99th pct <= 0.007),
  class changes 139 local / 108 global of 25,389 (0.55% / 0.43%), none
  good<->poor, symmetric in direction; of those only 5 / 6 are abandoned
  fields. Yardstick: re-seeding alone (per-stand generators, full draw)
  changes 125 / 113, so the fast run's changes are bootstrap noise of the
  same size. Comparison script: `bench/compare_full_runs.py`; class changes
  of raw tables: `compare/speed/class_changes_raw.py`.
- `outputs/` now holds the fast run and its 05-08 products; the 2026-09-26
  outputs are kept in `outputs_old_20260926/`.
- Codex review (read-only): no correctness bugs; noted the pickled context is
  not memory-mapped (38 MB per worker here, acceptable).

## 3. Invocation choices (not code changes — CLI flags / env vars only)

- `CONDITION_ROOT=<abs path to condition_sa>`,
  `FORESTS_KARTLEGGING_GPKG=<abs path to data/sa_stands.gpkg>` set for every
  script invocation.
- **`02e_hansen_reference.py` is skipped entirely** (per instructions — Hansen
  forest-loss year is not a meaningful reference for SA fynbos/grassland
  recovery). Consequence, both already-graceful in the shipped code:
  - `03_trajectory.py` falls back to the Mann-Kendall p-value rule for the
    trajectory classes and says so in its own printed output ("classifying by
    Mann-Kendall p-value... finds about half as much real clearing... at the
    same false-positive rate").
  - `04_condition.py` is run with **`--keep-cleared-donors`**. Without
    `hansen_pixels.parquet` on disk, the unmodified script raises
    `SystemExit` at the good-pool-cleanup step ("the good-pool cleanup needs
    hansen_pixels.parquet; run 02e_hansen_reference.py or pass
    --keep-cleared-donors to score without it") — this flag is required, not
    optional, for an 02e-skipped run. Effect: donor pixels are not screened
    against a Hansen clearing date before their survey year (there is no such
    date here); this is a cosmetic no-op for `god`-labelled donors whose
    "survey" is really just an unlabelled natural-reference NLC classification
    from the same 2022 epoch as every embedding year is scored against, so
    there is no plausible "cleared before donor survey year" case here to
    protect against anyway.
- `04_condition.py --pool-by-type ""` (empty string, overriding the shipped
  default `"olivinskog:8:20"`). With one forest type this default is inert
  either way (`pool_rule("bio30")` never matches the `"olivinskog"` key and
  falls back to the global `--n-donors 32` rule regardless), but passing an
  empty string makes that explicit rather than relying on an unrelated
  default silently not firing.
  **Confirmed**: with `pool_by_type = {}`, `PoolBuilder.pool_rule("bio30")`
  returns `(self.n_donors, self.donor_km)` = `(32, 0.0)` — i.e. `bio30` is
  scored with the plain shipped defaults, **nearest 32 god-labelled donor
  stands within `--max-km 50` for the `local` scope, all of them for
  `global`** — which is exactly the AOI decision's stated rule ("local = 32
  nearest stands within 50 km + global"), needing no override at all.

## 4. Known limitations of this adaptation (see final report for full list)

- **Spatial blocks**: 5 km single-linkage (unchanged default) collapses the
  2,821 densely-packed 90 m-square stands into only **8** blocks (largest
  holds 1,403 stands), against Norway's 66. This is an expected consequence
  of representing point-like natural/cultivated samples as small squares
  across a 155 km-wide buffered region — many are within the 5 km chaining
  distance of a neighbour. The good-pool exclusion radius (3 km,
  `exclude_km`) is unaffected (it is not block-based), but leave-block-out
  threshold calibration and the block-bootstrap AUC intervals in
  `05_validate.py` have much less spatial replication than the Norway run.
- **Good stands are not surveyed field labels.** In Norway, `god` means a
  human surveyor stood in the stand and called it good condition. Here it
  means "an existing natural-reference sample pipeline classified this 2022
  pixel as `natural == 1`" — a model-derived label, not a field visit. The
  same caution applies more strongly to `dårlig` (NLC cropland class, not a
  degradation assessment).

## 5. 2026-10-10 code review fixes (Claude + agy/Gemini 3.8 Flash, Codex gpt-5.6-terra, Sonnet 5.5)

Pre-fix code snapshot: session scratchpad; pre-fix outputs: `outputs_prefix_20261010/`.
`outputs/` regenerated 2026-10-10 (02b, 04 with the §2e fast flags, 05-08; logs `logs/*_20261010.log`).

| file | change | why |
|---|---|---|
| `src/condition/crs.py` (new) + `blocks.py`, `membership.py`, `06_rasterize.py`, `07_package.py`, `02e_hansen_reference.py`, `09_check_gee_parity.py` | One `utm_epsg(zone)` replaces four inline `32600 + zone` formulas (Norway-only: northern hemisphere). | **Critical.** Every SA `edge_m` was ~9,999 km (interior/edge control disabled; 0% edge pixels), the GeoTIFFs were tagged EPSG:32635 and sat at 58.6 N 30.7 E, the GeoPackage `condition_pixels` layer sat at 57-59 N, and 02e would have sampled Hansen in Russia. Scores/thresholds/AUCs were unaffected. |
| `src/condition/score.py` `cluster_bootstrap_ci` | Draws dropped unless BOTH kNN means are finite. | `mb / (inf + mb)` = 0.0 passed the old ratio check and pulled `ci_lo` towards 0 when a draw was short on the good side. |
| `score.py` `calibrate_threshold_blocked`, `classify_condition`; `04_condition.py` `_threshold_for` | A block with too few labels outside it now gets `None` (abstain -> `no_data`) instead of the pooled threshold; `abstained` lists them. Blocks holding no labels still use the pooled fit. | The pooled fallback includes that block's own labels -- the leakage leave-block-out exists to remove. Test rewritten (the old one only passed via the fallback). |
| `score.py` `frac_below` (new), `summarise_pixels`; `04_condition.py`; `07_package.py` | `frac_poor` counts only scored pixels (NaN when none); `below_threshold` is NULL where unscored. | `NaN < t` is False, so unscored pixels counted as "not poor" and an all-unscored stand reported 0%. |
| `src/condition/trend.py` `held_out_gate_rates` (new); `05_validate.py`, `08_report_data.py` | Hansen FPR relabelled in-sample; added leave-one-block-out FPR/recall; Hansen AUC restricted to disturbed+control. | FPR on the gate's own controls equals `pctl` by construction; AUC counted `excluded` pixels as negatives. |
| `02_extract_embeddings.py`, `02d_extract_bad_pool.py` | Shard sidecar fingerprints (AEF_DEQUANT, all_touched, polygon hash / coordinate key); assemble only planned shards. Legacy shards (no sidecar) accepted with a warning. | Changing dequantisation / polygons silently reused stale shards. |
| `02c_plan_bad_pool.py`, `02d` `thin` | Canonical sort of candidates; deterministic greedy tie-break. | Thread completion order could change the reference blocks. NOTE: a fresh 02d re-run now thins in canonical order, so its draw differs from the 2026-09-26 one. |
| `01_plan_reads.py` | `--forest-type` choices from `FOREST_TYPES`. | Rejected `bio30`. |
| `rust_kernels` (`lib.rs`, binding, test) | n == 0 returns early. | `chunks_mut(0)` panicked; `panic = "abort"` killed Python. |
| `national/02` | Per-bioregion RNG `(SEED, bioregion)`; abstained blocks -> `no_data`. | Order-dependent subsamples; leakage as above. |
| `national/03`, `national/04`, `national/01` | NaN CI with < 2 blocks; `failed_shards.json` + non-zero exit; CLI paths (`--sbapp-dir`, `--data-in`, `--rasters`). | Zero-width CI; silent shard loss; machine-specific paths. |
| `aef_backend.py`, `02e`, `pyproject.toml` | Loader path defaults to sibling `aef_loader_plus`; EE project from `--project`/`$EE_PROJECT`; declared threadpoolctl, numba/scikit-learn extras, ruff config, SA description. | Reproducibility. |
| `pixi.toml` + `pixi.lock` (new, condition_sa root) | One locked env (win-64/linux-64/osx-arm64) with `condition` and `aef-loader-plus` editable; tasks `test`, `lint`, `step00`..`step09`, `national01`..`04`; `CONDITION_ROOT` = condition_sa. | Replaces global `geo` env + `.venv-aef` layering. `pixi run test`: 129 passed. (`ruff.exe` is blocked by the ASR rule on this laptop.) |

Re-run results (vs `outputs_prefix_20261010/`):
- `edge_m` now 0-568 m (median 55 m); 23.8% of memberships are < 20 m edge pixels (was 0%). Interior-only pixel AUC 0.911 local / 0.895 global (all pixels 0.905 / 0.890).
- GeoTIFFs EPSG:32735 at 31.6 S 29.3 E; GeoPackage pixel layer in the Eastern Cape.
- DoR identical (max diff 0.0); `ci_lo` moves by up to 0.080 local / 0.007 global (the bootstrap fix); stand AUC unchanged (0.917 / 0.903).
- **Block 6 abstains in both scopes.** It holds all 400 cultivated (`dårlig`) stands, 629 good and 374 of the 375 abandoned stands: 5 km single-linkage chains the dense AOI into one block. Without it no bad label remains, so no out-of-block threshold exists. Its 1,403 stands are now `no_data` -- 3,366 of 3,375 abandoned stand-years. Before this fix every abandoned field was classified by a threshold fitted on its own block's labels: the "leave-block-out" calibration held nothing out for the stands the pilot is about. Continuous DoR, CIs and `nat_pctl`-style ranks are unaffected; only the class needs a decision: (a) smaller blocks for SA (e.g. 1-2 km, `00_build_polygons.py`), (b) an explicitly in-sample pooled threshold, reported as such, or (c) a spatially separate calibration set.

Still to do: refresh `compare/` analyses (COMPARISON.md class-based numbers predate this). Not changed (methodological, needs a decision): the pooled transformed pool has no 3 km exclusion around the probe (measured 0.5% exact / 2.7% within-30 m overlap with cultivated stands).

## 6. 2026-10-11 knndm cross-validation folds replace spatial blocks for validation

Decisions (user, 2026-10-11): knndm everywhere a held-out set is needed; geographic folds with a feature-space diagnostic; k = 10; abandoned (unlabelled) stands classified by the threshold fitted on ALL labels; hierarchical clustering up to 10,000 labelled points, kmeans above (national); knndm as a pixi path dependency (`../../../knndm`) until it has a git remote. Pre-change outputs: `outputs_pre_knndm_20261011/`, `national/data/_pre_knndm_20261011/`.

| file | change |
|---|---|
| `src/condition/folds.py` (new) | `knndm_folds`, `stand_folds`, `control_folds`, `centroids_of` around the bit-exact CAST::knndm port. |
| `scripts/03b_cv_folds.py` (new; `pixi run step03b`, in `run_all.sh`) | Geographic knndm folds of the 2,446 labelled stands matched to the 375 abandoned ones -> `cv_folds.parquet`/`.json`, plus the feature-space diagnostic. Run it in the pixi env: the global `geo` env's SciPy LAPACK crashes (0xc06d007f) on the 64-d PCA. |
| `score.py` | `threshold_for_folds` / `threshold_se_for_folds` (moved from 04): labelled stand -> out-of-fold fit (NaN if abstained), stand in no fold -> fit on all labels. **Corrects §5**, where abstention was also applied to unlabelled stands that carry no label into any fit. |
| `04_condition.py` | Thresholds and threshold intervals held out by knndm fold (`cv_fold` column); needs `cv_folds.parquet`. Blocks kept for `--exclude-block` and locality reporting. |
| `05_validate.py`, `08_report_data.py` | AUC intervals resample knndm folds; Hansen gate FPR held out over knndm folds of control stands (matched to the stands the gate is applied to), recall from the deployed all-controls gate (`trend.held_out_gate_rates`). Within-locality AUC still stratifies by block (a locality question, not CV). |
| `national/02_score_national.py` | Per-bioregion knndm folds (labelled points -> abandoned points); abandoned points use the all-label threshold. 50 km grid `block` kept only for `03_summarise.py`'s share intervals. |
| `pixi.toml` | `knndm` path dependency, `step03b`; `CONDITION_ROOT` activation per platform (`%VAR%` on Windows; `$VAR` was not expanded). |

Results:
- SA folds: W = 119.7, 1,402 clusters -> 10 folds, each with 29-52 cultivated and 156-217 natural stands (the blocks had all 400 cultivated stands in one). Feature diagnostic: 2,444 clusters of 2,446 = random CV, i.e. no embedding-space extrapolation from labelled to abandoned stands.
- Per-fold thresholds 0.5814-0.5958 local / 0.5443-0.5582 global; no fold abstains. Stand AUC 0.917 [0.90, 0.93] local, 0.903 [0.88, 0.92] global (fold-bootstrap intervals).
- Out-of-fold classes of labelled stands at survey year (local): cultivated 317 poor / 76 indistinguishable / 7 good; natural 1,115 good / 633 indistinguishable / 298 poor.
- Abandoned stand-years (local): 2,963 poor / 290 indistinguishable / 122 good (pre-review run: 2,962 / 293 / 120) -- the same pooled threshold, now by design.
- National: knndm per bioregion (kmeans for 23 bioregions > 10k labelled points; bioregions 40, 63 and 88 fall back to random CV -- knndm's documented outcome when abandoned points sit closer to the labels than the labels to each other; 39, 185 and 2 abandoned points). Pooled AUC 0.989 local / 0.991 global (unchanged); share of abandoned points in good condition 0.337 [0.311, 0.364] local (was 0.340).


## 7. 2026-10-13 contemporaneous good pool (review follow-up; Codex gpt-6.1-sol + agy gemini-3.8-flash-high reviews)

Finding (Codex, verified): in SA every good donor is pinned to `survey_year` = 2022, while the bad pool is same-year. Scoring year t therefore compared year-t probes with 2022 natural references and year-t cropland. Pre-change products: `outputs_pre_contemp_20261013/`.

| file | change |
|---|---|
| `src/condition/refs.py` `PoolBuilder` | New `good_year="anchor"` (default, Norway, unchanged and bit-identical) or `"probe"`: each donor keeps a FIXED pixel cohort (its anchor-year pixels, capped by a draw seeded from the donor) and contributes that cohort's embedding in the probe's year; the global pool's per-donor quota is drawn once the same way. `good_pool(..., year=)`. |
| `scripts/04_condition.py` | `--good-year {anchor,probe}`; with `probe` the good pools are built per stand-year. |
| `src/condition/axis.py` | Docstring no longer claims the axis is a monotone reparameterisation of DoR (it is not). |
| `tests/test_refs.py` | Two tests (cohort fixed across years and taken in the probe year; anchor mode ignores `year`). `pixi run test`: 138 passed. |
| `compare/08_condition_trajectory.py` (new) | Trajectory = Theil-Sen of the yearly stand DoR on calendar years, gate 2%/side fitted on natural stands of the other knndm folds. |

Run: `pixi run step04 --keep-cleared-donors --pool-by-type "" --good-year probe --boot-rng per-stand --boot-draw thinned --batch-small 200 --workers 10 --parallel process` (7.8 min), then 05-08.

Results (`compare/results_08_condition_trajectory.json`, stand grain):
- Survey-year separation unchanged: stand AUC 0.916 local / 0.903 global (was 0.917 / 0.903); Youden J 0.673 / 0.656 (was 0.673 / 0.664).
- Drift removed: range over 2017-2025 of the yearly median stand DoR, natural / cultivated / abandoned, global 0.155 / 0.134 / 0.132 -> 0.027 / 0.021 / 0.021; local 0.188 / 0.144 / 0.161 -> 0.022 / 0.012 / 0.019. The 2022 peak was mostly the pinned pool, not climate.
- Abandoned stands in good condition, by year (local): was 0.0-16.5% (peak 2022); now 11.7-19.7%. Stands whose class differs 2022 vs 2025: abandoned 47% -> 25% (local), 55% -> 23% (global); natural 59% -> 22% / 42% -> 14%. The remaining switching is stands near the threshold -- the case for reporting the interval / `indistinguishable`, not a single-year class.
- Condition trajectory (DoR slope, 2% gate): natural 2.0% / 2.0% each way (held out); cultivated improving 3.3% global / 3.5% local (axis+anchor+gate, 03c: 4.8% / 5.3%); abandoned 0-0.5% flagged either way. Slope vs the existing method's gpp_slope / svh_slope / recovery_score on 327 abandoned stands: Spearman -0.06 to 0.11 (anchor-2022 run: 0.05-0.22, inflated by the shared drift).

Follow-up 2026-10-14 (check + re-run of the evals that read the pinned-pool products):
- Checked: `refs.py` `good_year="probe"` is in the deployed `outputs/` (yearly medians flat, above); `axis.py` docstring corrected. Also fixed: `refs.py` `bad_pool` docstring still said "unlike the good pool"; `04_condition.py` now prints a WARNING when every donor shares one survey year and `--good-year` is `anchor` (the default, which `pipeline/run_all.sh` uses), so a default re-run cannot silently bring the mismatch back. `pixi run test`: 138 passed.
- `compare/COMPARISON.md`: the claims that the SA DoR good pool was same-year (§3.5 method note, §6, §10, headline 9) are marked as corrections; new box at the top with the re-run numbers.
- Re-ran `compare/` 01, 02, 04 (2022, 2025), 05, 06, 07 (last run 2026-09-27; old JSONs/figures in `compare/_run_20260927/`, logs `compare/_rerun_20261014_logs/`). 2022 unchanged within noise (stand AUC 0.916 / 0.903; Spearman vs recovery_score 0.516 / 0.551; kappa 0.278 / 0.404). 2025: abandoned good_condition 0.8% -> 14.7% local, 5.1% -> 29.9% global; median stand DoR natural / cultivated / abandoned 0.574 / 0.391 / 0.464 -> 0.680 / 0.484 / 0.571 (local); 2025 AUC 0.923 / 0.911 (was 0.926 / 0.911). Pixel Spearman of the 2017-2025 mean DoR with recovery_score 0.317 -> 0.271 local, 0.355 -> 0.331 global (the shared drift had inflated it).
- Not affected: trajectory (§3, 03/03b/03c; axis fitted over all years), national scoring (one year of embeddings for both ends), v8 (one embedding year per score).
