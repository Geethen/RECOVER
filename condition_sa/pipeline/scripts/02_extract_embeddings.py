#!/usr/bin/env python
"""Step 2 -- download the AlphaEarth embeddings for every polygon pixel, 2017-2025.

Reads straight from the Source Cooperative mirror: no Earth Engine account, no
quota, no export job. See `condition.aef` for why this is block-aligned and what
that buys.

The unit of work and of resume is one (tile, year): each writes a parquet shard
under `data/cache/pixels/`, and a re-run skips shards that already exist. Tiles
run concurrently -- the workload is entirely network-bound, so threads (not
processes) are the right tool and the GIL is irrelevant.

Output: `outputs/data/polygon_pixels.parquet`, long-format, one row per
(poly_id, year, pixel) with A00..A63 plus the pixel's UTM x/y.

Run:
    ~/.pixi/envs/geo/bin/python condition/scripts/02_extract_embeddings.py
    ... --years 2024 --forest-type kalklindeskog --workers 8     # smoke run
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: F401

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd
import pandas as pd

from condition.aef import extract_from_tile, tiles_for_geometries
from condition.paths import (
    AEF_DEQUANT,
    AEF_YEARS,
    BANDS,
    CACHE,
    OUT_DATA,
    POLY_PIXELS,
)

POLY_GEO = OUT_DATA / "polygons_geo.parquet"
SHARDS = CACHE / "pixels"


def shard_path(tile) -> Path:
    return SHARDS / f"{int(tile.year)}_{tile.utm_zone}_{tile.tile_id}.parquet"


def compute_fingerprint(
    poly: gpd.GeoDataFrame,
    all_touched: bool,
    aef_dequant: str = AEF_DEQUANT,
) -> str:
    """Short fingerprint (sha256, 16 hex chars) of settings that change shard content.

    Keys on AEF_DEQUANT, all_touched, and a hash of the input polygons' poly_id
    and WKB geometry in the plan's order.
    """
    poly_h = hashlib.sha256()
    for pid, geom in zip(poly["poly_id"], poly["geometry"]):
        poly_h.update(str(pid).encode("utf-8"))
        poly_h.update(geom.wkb if geom is not None else b"")
    poly_digest = poly_h.hexdigest()

    h = hashlib.sha256()
    h.update(f"aef_dequant={aef_dequant}\n".encode("utf-8"))
    h.update(f"all_touched={all_touched}\n".encode("utf-8"))
    h.update(f"polygons={poly_digest}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def write_sidecar(shard_parquet: Path, fingerprint: str) -> None:
    """Write sidecar JSON next to the shard parquet."""
    sidecar = shard_parquet.with_suffix(".json")
    meta = {
        "fingerprint": fingerprint,
        "aef_dequant": AEF_DEQUANT,
        "created": datetime.now(timezone.utc).isoformat(),
    }
    tmp = sidecar.with_suffix(".json.part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    tmp.replace(sidecar)


def check_shard_status(shard_parquet: Path, expected_fp: str) -> str:
    """Check cache status of a shard.

    Returns:
      'missing': parquet file does not exist
      'match': parquet exists and sidecar json matches expected fingerprint
      'legacy': parquet exists but has no sidecar json (accepted)
      'mismatch': parquet exists but sidecar json does not match expected fingerprint
    """
    if not shard_parquet.exists():
        return "missing"
    sidecar = shard_parquet.with_suffix(".json")
    if not sidecar.exists():
        return "legacy"
    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("fingerprint") == expected_fp:
            return "match"
        return "mismatch"
    except Exception:
        return "mismatch"


def run_tile(
    tile, poly: gpd.GeoDataFrame, all_touched: bool, fingerprint: str,
    attempts: int = 3, backend: str = "auto",
) -> tuple[str, int, float]:
    out = shard_path(tile)
    status = check_shard_status(out, fingerprint)
    if status in ("match", "legacy"):
        return out.name, -1, 0.0
    t0 = time.time()
    # GDAL retries individual range requests (GDAL_HTTP_RETRY_CODES in
    # condition.aef), but a tile can still fail outright when Cloudflare sheds
    # load. Retry the whole tile with a backoff before giving up on it -- a
    # dropped tile is a silent hole in the pixel table, and the shard-exists
    # check means a later re-run would consider it done.
    for attempt in range(1, attempts + 1):
        try:
            df = extract_from_tile(tile, poly, id_col="poly_id",
                                   all_touched=all_touched, backend=backend)
            break
        except Exception:  # noqa: BLE001
            if attempt == attempts:
                raise
            time.sleep(5 * 2 ** (attempt - 1))
    # Downcast: 64 float32 bands is 256 B/pixel and this table has ~1e6 rows.
    for c in BANDS:
        if c in df.columns:
            df[c] = df[c].astype("float32")
    tmp = out.with_suffix(".part")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(out)
    write_sidecar(out, fingerprint)
    return out.name, len(df), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs="*", default=list(AEF_YEARS))
    ap.add_argument("--forest-type", choices=["olivinskog", "kalklindeskog"])
    ap.add_argument("--workers", type=int, default=6,
                    help="concurrent tiles. Above ~8 the Cloudflare front end "
                         "starts shedding requests (520/522/525); the retry "
                         "absorbs that but throughput stops improving.")
    ap.add_argument("--all-touched", action="store_true",
                    help="include pixels a polygon merely clips, not just those "
                         "whose centre it contains (raises edge contamination)")
    ap.add_argument("--backend", choices=["auto", "gdal", "loader"], default="auto",
                    help="who fetches the blocks. `gdal` is rasterio over "
                         "/vsicurl, the shipped reader. `loader` is "
                         "aef_loader_plus: it caches each tile's parsed COG "
                         "header (2.3 s -> 0.07 s, so a re-run stops paying "
                         "~8 min of header parsing over the 270 shards here) "
                         "and fetches a tile's blocks concurrently rather than "
                         "one after the next (~1.15x on the transfer, which is "
                         "bandwidth-bound). Both return the same int8 -- "
                         "tests/test_aef_backend.py checks that block for block")
    ap.add_argument("--limit", type=int, help="stop after N tiles (smoke test)")
    args = ap.parse_args()

    SHARDS.mkdir(parents=True, exist_ok=True)
    poly = gpd.read_parquet(POLY_GEO)
    if args.forest_type:
        poly = poly[poly.forest_type == args.forest_type]
    poly = poly[["poly_id", "geometry"]]

    fp = compute_fingerprint(poly, args.all_touched)

    tiles = tiles_for_geometries(poly, args.years)
    if args.limit:
        tiles = tiles.head(args.limit)

    todo = []
    n_legacy = 0
    n_mismatch = 0
    for t in tiles.itertuples():
        p = shard_path(t)
        status = check_shard_status(p, fp)
        if status == "match":
            continue
        elif status == "legacy":
            n_legacy += 1
        elif status == "mismatch":
            n_mismatch += 1
            todo.append(t)
        else:  # "missing"
            todo.append(t)

    if n_mismatch > 0:
        print(f"  {n_mismatch} shards have mismatching settings fingerprint and will be re-extracted")
    if n_legacy > 0:
        print(f"  warning: {n_legacy} legacy shards have no sidecar metadata; accepting existing cache")

    print(f"{len(poly)} polygons | {len(tiles)} (tile, year) shards, "
          f"{len(todo)} to fetch, {len(tiles) - len(todo)} cached")

    t0 = time.time()
    done = 0
    failed: list[tuple[int, str, str]] = []
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_tile, t, poly, args.all_touched, fp,
                              backend=args.backend): t for t in todo}
            for f in as_completed(futs):
                t = futs[f]
                try:
                    name, n, dt = f.result()
                except Exception as exc:  # noqa: BLE001 - one bad tile must not sink the run
                    failed.append((int(t.year), t.tile_id, f"{type(exc).__name__}: {exc}"))
                    print(f"  ! {t.year} {t.tile_id}: {type(exc).__name__}: {exc}")
                    continue
                done += 1
                print(f"  [{done}/{len(todo)}] {name} {n:>7} px {dt:5.1f}s "
                      f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)

    if failed:
        print(f"\n{len(failed)} tiles failed after retries and wrote NO shard, so a "
              "re-run will pick them up:")
        for yr, tid, err in failed:
            print(f"  {yr} {tid}: {err}")

    # Read only shards belonging to the current plan and requested years
    planned_shards = [shard_path(t) for t in tiles.itertuples()]
    shards = sorted(set(p for p in planned_shards if p.exists()))
    if not shards:
        raise SystemExit("no shards written")
    df = pd.concat((pd.read_parquet(p) for p in shards), ignore_index=True)
    # A polygon on a tile seam is read from both tiles; the two reads agree, so
    # dedupe on the pixel's own identity rather than trusting read order.
    df = df.drop_duplicates(subset=["poly_id", "year", "x", "y"])
    df.to_parquet(POLY_PIXELS, index=False, compression="zstd")

    print(f"\n{len(df):,} pixel-years for {df.poly_id.nunique()} polygons "
          f"-> {POLY_PIXELS}")
    print(df.groupby("year").size().to_string())
    covered = df.groupby("poly_id")["year"].nunique()
    print(f"\nyears per polygon: median {covered.median():.0f}, "
          f"{int((covered < len(args.years)).sum())} polygons have gaps")


if __name__ == "__main__":
    main()
