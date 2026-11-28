#!/usr/bin/env python
"""Cold, single-shard AEF extraction timing for one backend (gdal or loader).

Run once per (backend, shard) combination, each as its own process, so
process-local caches (rasterio's VSI_CACHE, the loader's manifest cache) start
empty every time -- that is what makes the timing "cold". Writes the extracted
long-format DataFrame (poly_id, year, utm_zone, x, y, A00..A63) to
--out as parquet, for the identical-bytes check in compare_bytes.py, plus one
JSON line of timing/row-count to stdout.

CONDITION_ROOT is set to a private scratch dir *before* importing `condition`,
so paths.CACHE / paths.OUT_DATA never touch the real condition_sa/data/cache or
condition_sa/outputs. Polygons and the AEF tile index are read straight out of
the real tree (read-only) via explicit paths, not through condition.paths.

Usage:
    python bench_shard.py --backend gdal   --year 2017 \
        --tile-id x8121p0qtb9yyoam3-0000008192-0000008192 \
        --scratch-root .../bench/aef/_scratch/gdal_small --out gdal_small.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REAL_ROOT = Path("C:/Users/geethen.singh/projects/postdoc2/code/condition_sa")
REAL_AEF_INDEX = REAL_ROOT / "data" / "cache" / "aef_index.parquet"
REAL_POLY_GEO = REAL_ROOT / "outputs" / "data" / "polygons_geo.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["gdal", "loader"], required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--tile-id", required=True)
    ap.add_argument("--scratch-root", required=True,
                     help="private CONDITION_ROOT for this run; must not exist "
                          "yet if you want a cold manifest cache")
    ap.add_argument("--out", required=True, help="where to write the extracted rows")
    ap.add_argument("--batch-blocks", type=int, default=None,
                     help="override condition.aef_backend.BATCH_BLOCKS")
    ap.add_argument("--max-concurrency", type=int, default=None,
                     help="override condition.aef_backend.MAX_CONCURRENCY")
    ap.add_argument("--manifest-cache", choices=["on", "off"], default="on",
                     help="'off' passes manifest_cache=None to LoaderTile "
                          "(no on-disk manifest cache at all)")
    args = ap.parse_args()

    scratch = Path(args.scratch_root)
    (scratch / "data" / "cache").mkdir(parents=True, exist_ok=True)
    # Copy the real tile index in (local file copy, not a network download) so
    # tiles_for_geometries()/aef_backend._tile_info() never trigger
    # ensure_index()'s ~78MB fetch from a fresh scratch root.
    scratch_index = scratch / "data" / "cache" / "aef_index.parquet"
    if not scratch_index.exists():
        import shutil
        shutil.copyfile(REAL_AEF_INDEX, scratch_index)

    os.environ["CONDITION_ROOT"] = str(scratch)
    os.environ.setdefault("AEF_LOADER_PATH",
                           "P:/154001_nyvest/landcover_Geethen/aef_loader_plus")

    sys.path.insert(0, str(REAL_ROOT / "pipeline" / "src"))
    import geopandas as gpd

    from condition.aef import tiles_for_geometries, extract_from_tile
    import condition.aef_backend as aef_backend

    if args.batch_blocks is not None:
        aef_backend.BATCH_BLOCKS = args.batch_blocks
    if args.max_concurrency is not None:
        aef_backend.MAX_CONCURRENCY = args.max_concurrency

    if args.backend == "loader":
        assert aef_backend.loader_available(), (
            "aef_loader_plus is not importable -- check AEF_LOADER_PATH and "
            "that this process is running under .venv-aef")

    poly = gpd.read_parquet(REAL_POLY_GEO)[["poly_id", "geometry"]]
    tiles = tiles_for_geometries(poly, [args.year], index=scratch_index)
    row = tiles[tiles["tile_id"] == args.tile_id]
    if row.empty:
        raise SystemExit(f"tile_id {args.tile_id!r} year {args.year} not found "
                          f"in the index intersected with these polygons")
    tile = row.iloc[0].to_dict()

    if args.manifest_cache == "off" and args.backend == "loader":
        # Patch LoaderTile's default so this run never touches disk for the
        # manifest -- used only for the tuning-knob comparison.
        orig_init = aef_backend.LoaderTile.__init__

        def _init_no_cache(self, tile, manifest_cache=None):
            orig_init(self, tile, manifest_cache=None)

        aef_backend.LoaderTile.__init__ = _init_no_cache

    t0 = time.time()
    df = extract_from_tile(tile, poly, id_col="poly_id", all_touched=False,
                            backend=args.backend)
    dt = time.time() - t0

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False, compression="zstd")

    print(json.dumps({
        "backend": args.backend, "year": args.year, "tile_id": args.tile_id,
        "n_px": len(df), "seconds": round(dt, 2),
        "batch_blocks": aef_backend.BATCH_BLOCKS,
        "max_concurrency": aef_backend.MAX_CONCURRENCY,
        "manifest_cache": args.manifest_cache,
    }))


if __name__ == "__main__":
    main()
