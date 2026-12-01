"""Extracts AlphaEarth embeddings for every old-field pixel (workflow/inputs/oldfield_points.py) in the given years.

It uses the same reader as workflow/inputs/embeddings_extract.py (balanced chunk profile, shared VirtualTiffReader,
4 attempts per shard). One shard is one year x one AEF tile, written as <year>_<cell>.parquet with the columns
pid (int64) and A00..A63 (float32, NaN for nodata). Finished shards are skipped, so a rerun resumes. Cost is set
by the number of distinct 1024 px AEF blocks times years (about 7,800 blocks hold old-field pixels). Failed shards
are listed in failed_shards.json and the script exits with an error; run it again to retry them.

Inputs:  data/extracted/aef/abandoned/points.parquet (or the file named by --points)
Outputs: data/extracted/aef/abandoned/<year>_<tag><cell>.parquet shards, failed_shards*.json
Run:     pixi run python workflow/inputs/oldfield_embeddings.py --years 2022,2025
         re-extracted tiles: add --points points_fill.parquet --tag fill_  (shards <year>_fill_<cell>.parquet)
         --cells N limits the run to the N smallest tiles (for a timing test)
"""
from __future__ import annotations

import paths
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ex = paths.load_script("inputs/embeddings_extract.py", "ex04")

OUT = paths.EXTRACTED / "aef" / "abandoned"
EMB = ex.EMB


async def run(pts, years, concurrency, shards_in_flight, cells, tag=""):
    index = ex.AEFIndex()
    await index.download()
    index.load()
    cache = OUT.parent / "manifests"
    cache.mkdir(parents=True, exist_ok=True)
    groups = {c: g for c, g in pts.groupby("cell", observed=True)}
    todo = [(y, c) for y in years for c in cells if not (OUT / f"{y}_{tag}{c}.parquet").exists()]
    n_pts = sum(len(groups[c]) for _, c in todo)
    print(f"{len(cells)} tiles, {len(todo)} shards to do, {n_pts:,} pixel-years", flush=True)
    t0, done, px_done = time.time(), 0, 0
    failed = []
    sem = asyncio.Semaphore(shards_in_flight)

    async def one(y, c):
        nonlocal done, px_done
        async with sem:
            p = groups[c]
            t = time.time()
            for attempt in range(4):
                try:
                    df = await ex.aextract_points(list(zip(p["lon"], p["lat"])), y, index=index,
                                                  reader=reader, point_id=p["pid"].tolist())
                    break
                except Exception as exc:
                    print(f"  retry {attempt + 1} {y} {c}: {type(exc).__name__}: {exc}", flush=True)
                    await asyncio.sleep(10 * (attempt + 1))
            else:
                print(f"  FAILED {y} {c}", flush=True)
                failed.append({"year": int(y), "cell": str(c), "n_points": len(p)})
                return
            df = df.rename(columns={"point_id": "pid"})[["pid"] + EMB]
            df["pid"] = df["pid"].astype(np.int64)
            df[EMB] = df[EMB].astype(np.float32)
            tmp = OUT / f"{y}_{tag}{c}.tmp.parquet"
            df.to_parquet(tmp, index=False)
            tmp.replace(OUT / f"{y}_{tag}{c}.parquet")
            done += 1
            px_done += len(p)
            el = time.time() - t0
            print(f"[{done}/{len(todo)}] {y} {c}: {len(p):,} px, {time.time() - t:.0f}s "
                  f"(elapsed {el / 60:.1f} min, eta {el / px_done * (n_pts - px_done) / 60:.0f} min by pixels)",
                  flush=True)

    async with ex.VirtualTiffReader(manifest_cache_dir=cache, max_read_concurrency=concurrency) as reader:
        await asyncio.gather(*(one(y, c) for y, c in todo))
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2022,2025")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--cells", type=int, default=0, help="only the N smallest tiles (timing test)")
    ap.add_argument("--points", default="points.parquet", help="points_fill.parquet for the re-extracted tiles")
    ap.add_argument("--tag", default="", help="shard name prefix after the year, e.g. fill_ (2026-10-18)")
    args = ap.parse_args()
    years = [int(v) for v in args.years.split(",")]
    pts = pd.read_parquet(OUT / args.points, columns=["pid", "lon", "lat", "cell"])
    size = pts["cell"].value_counts()
    cells = list(size.sort_values().index[:args.cells]) if args.cells else list(size.index)   # biggest first
    failed = asyncio.run(run(pts, years, args.concurrency, args.shards, cells, args.tag))
    (OUT / f"failed_shards{args.tag.rstrip('_') and '_' + args.tag.rstrip('_')}.json").write_text(json.dumps(failed, indent=1))
    if failed:
        print(f"{len(failed)} shard(s) FAILED; re-run to retry", flush=True)
        sys.exit(1)
    print("all shards extracted", flush=True)


if __name__ == "__main__":
    main()
