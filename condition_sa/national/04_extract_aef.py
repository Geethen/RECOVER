"""Extract AlphaEarth 2017-2025 embeddings at points with aef_loader_plus.

Scopes
  thicket : every expert thicket-condition point (SBAPP_Stephni round 1+2 labels and the
            RF training points) plus every national reference/abandoned point that falls in
            the same 10 km AEF blocks (those supply the natural / converted pools).
  sample  : a stratified sample of AEF blocks per bioregion (--blocks-per-bio), all
            national points inside the chosen blocks (for national trajectories).

Why block-based: an AEF COG is stored as 1024 px x 64-band blocks, and one pixel costs
the whole block (~28 MB). Cost is set by distinct blocks x years, so points are chosen
by block, not individually.

Output: national/data/aef/<scope>/<year>_<cell>.parquet shards (resumable; existing
shards are skipped), plus national/data/aef/<scope>/points.parquet (the point list).
Values are float32, dequantised by the loader (signed square), NaN for nodata. Parity
against the stored GEE 2022 embeddings: cosine 1.0000 on 271 points (2026-10-10).

Run with the loader env:
  .venv-aef/Scripts/python.exe national/04_extract_aef.py --scope thicket
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "aef_loader_plus"))
import aef_loader.extract as _ex                                      # noqa: E402
from aef_loader import AEFIndex, VirtualTiffReader, aextract_points  # noqa: E402

CHUNKS = "balanced"


async def _open_tiles(tiles, reader, gcp_project):
    """aef_loader.extract._open_tiles with a selectable chunk profile.

    extract_points opens tiles at chunks="native" (64 single-band tasks per stored
    block). "balanced" returned bit-identical values ~1.7x faster on a 16-block
    shard here (49.7 s vs 82.7 s, 2026-10-10). Requires the shared `reader`.
    """
    sem = asyncio.Semaphore(_ex._OPEN_CONCURRENCY)

    async def one(t):
        async with sem:
            tree = await reader.open_tiles_by_zone([t], chunks=CHUNKS)
        return t.path, tree[next(iter(tree.children))].to_dataset()
    return dict(await asyncio.gather(*[one(t) for t in tiles]))


_ex._open_tiles = _open_tiles

# Machine-specific inputs (thicket scope only): overridable with --sbapp-dir (or $SBAPP_DIR),
# --expert-csv, --training-csv.
SBAPP = Path(os.environ.get("SBAPP_DIR", ROOT.parents[2] / "SBAPP_Stephni"))
EXPERT_CSV = Path("analysis") / "results" / "expert_labels_all.csv"
TRAINING_CSV = Path("training_data_updated_17_07_2026.csv")
YEARS = list(range(2017, 2026))
TILE_M = 81_920      # one AEF tile (8192 px x 10 m): shards = tiles, so no block is read twice
EMB = [f"A{i:02d}" for i in range(64)]


def block_keys(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Approximate AEF block id: UTM zone + 10,240 m grid cell in that zone (south)."""
    zone = np.floor((lon + 180) / 6).astype(int) + 1
    out = np.empty(len(lon), dtype=object)
    for z in np.unique(zone):
        m = zone == z
        x, y = Transformer.from_crs(4326, 32700 + int(z), always_xy=True).transform(lon[m], lat[m])
        bx, by = (np.asarray(x) // 10240).astype(int), (np.asarray(y) // 10240).astype(int)
        out[m] = [f"{z}_{a}_{b}" for a, b in zip(bx, by)]
    return out


def tile_keys(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Approximate AEF tile id: UTM zone + 81,920 m grid cell (shard key)."""
    zone = np.floor((lon + 180) / 6).astype(int) + 1
    out = np.empty(len(lon), dtype=object)
    for z in np.unique(zone):
        m = zone == z
        x, y = Transformer.from_crs(4326, 32700 + int(z), always_xy=True).transform(lon[m], lat[m])
        out[m] = [f"{z}_{a}_{b}" for a, b in zip((np.asarray(x) // TILE_M).astype(int),
                                                   (np.asarray(y) // TILE_M).astype(int))]
    return out


def expert_points(sbapp: Path, expert_csv: Path, training_csv: Path) -> pd.DataFrame:
    # Relative CSV paths are under the SBAPP dir; an absolute path wins (Path join semantics).
    e = pd.read_csv(sbapp / expert_csv)[["lon", "lat"]]
    t = pd.read_csv(sbapp / training_csv)[["lon", "lat"]]
    x = pd.concat([e, t]).round(6).drop_duplicates().reset_index(drop=True)
    x["pid"] = [f"exp_{i:05d}" for i in range(len(x))]
    x["kind"] = "expert"
    return x


def build_points(scope: str, blocks_per_bio: int, seed: int, sbapp: Path = SBAPP,
                 expert_csv: Path = EXPERT_CSV, training_csv: Path = TRAINING_CSV) -> pd.DataFrame:
    nat = pd.read_parquet(HERE / "data" / "points.parquet",
                          columns=["point_id", "lon", "lat", "role", "bioregion_id"])
    nat = nat[nat["role"] != "other"].reset_index(drop=True)
    nat["block"] = block_keys(nat["lon"].to_numpy(), nat["lat"].to_numpy())
    if scope == "thicket":
        ex = expert_points(sbapp, expert_csv, training_csv)
        ex["block"] = block_keys(ex["lon"].to_numpy(), ex["lat"].to_numpy())
        keep = nat[nat["block"].isin(set(ex["block"]))]
        pts = pd.concat([ex[["pid", "lon", "lat", "kind", "block"]],
                         keep.assign(pid="nat_" + keep["point_id"].astype(str), kind="national")
                             [["pid", "lon", "lat", "kind", "block"]]], ignore_index=True)
    else:
        rng = np.random.default_rng(seed)
        # Blocks that hold at least one abandoned point, sampled per bioregion.
        ab = nat[nat["role"] == "unlabelled"].groupby(["bioregion_id", "block"]).size().reset_index()
        chosen = set()
        for _, g in ab.groupby("bioregion_id"):
            n = min(blocks_per_bio, len(g))
            chosen |= set(rng.choice(g["block"].to_numpy(), n, replace=False))
        keep = nat[nat["block"].isin(chosen)]
        pts = keep.assign(pid="nat_" + keep["point_id"].astype(str), kind="national")[
            ["pid", "lon", "lat", "kind", "block"]].reset_index(drop=True)
    pts["cell"] = tile_keys(pts["lon"].to_numpy(), pts["lat"].to_numpy())
    return pts


async def run(pts: pd.DataFrame, out: Path, years: list[int], concurrency: int,
              shards_in_flight: int) -> list[dict]:
    """Extract all missing shards; returns the shards that failed after 4 attempts."""
    index = AEFIndex()
    await index.download()
    index.load()
    cache = out.parent / "manifests"
    cache.mkdir(parents=True, exist_ok=True)
    cells = sorted(pts["cell"].unique())
    todo = [(y, c) for y in years for c in cells if not (out / f"{y}_{c}.parquet").exists()]
    print(f"{len(pts):,} points, {pts['block'].nunique():,} blocks, {len(cells)} cells, "
          f"{len(todo)} of {len(years) * len(cells)} shards to do", flush=True)
    t0 = time.time()
    done = 0
    failed: list[dict] = []
    sem = asyncio.Semaphore(shards_in_flight)

    async def one(y, c):
        nonlocal done
        async with sem:
            p = pts[pts["cell"] == c]
            t = time.time()
            for attempt in range(4):
                try:
                    df = await aextract_points(list(zip(p["lon"], p["lat"])), y, index=index,
                                               reader=reader, point_id=p["pid"].tolist())
                    break
                except Exception as exc:          # network hiccups: back off and retry the shard
                    print(f"  retry {attempt + 1} {y} {c}: {type(exc).__name__}: {exc}", flush=True)
                    await asyncio.sleep(10 * (attempt + 1))
            else:
                print(f"  FAILED {y} {c}", flush=True)
                failed.append({"year": int(y), "cell": str(c), "n_points": len(p)})
                return
            df[EMB] = df[EMB].astype(np.float32)
            df.to_parquet(out / f"{y}_{c}.parquet", index=False)
            done += 1
            el = time.time() - t0
            print(f"[{done}/{len(todo)}] {y} {c}: {len(p):,} pts, {p['block'].nunique()} blocks, "
                  f"{time.time() - t:.0f}s (elapsed {el / 60:.1f} min, "
                  f"eta {el / done * (len(todo) - done) / 60:.0f} min)", flush=True)

    async with VirtualTiffReader(manifest_cache_dir=cache,
                                 max_read_concurrency=concurrency) as reader:
        await asyncio.gather(*(one(y, c) for y, c in todo))
    return failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["thicket", "sample"], required=True)
    ap.add_argument("--blocks-per-bio", type=int, default=30)
    ap.add_argument("--years", default="2017-2025")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shards", type=int, default=6, help="shards fetched concurrently")
    ap.add_argument("--sbapp-dir", type=Path, default=SBAPP,
                    help="SBAPP_Stephni checkout (thicket scope only; default $SBAPP_DIR)")
    ap.add_argument("--expert-csv", type=Path, default=EXPERT_CSV,
                    help="expert labels CSV, relative to --sbapp-dir")
    ap.add_argument("--training-csv", type=Path, default=TRAINING_CSV,
                    help="RF training points CSV, relative to --sbapp-dir")
    args = ap.parse_args()
    a, b = map(int, args.years.split("-"))
    out = HERE / "data" / "aef" / args.scope
    out.mkdir(parents=True, exist_ok=True)
    plist = out / "points.parquet"
    if plist.exists():
        pts = pd.read_parquet(plist)
    else:
        pts = build_points(args.scope, args.blocks_per_bio, args.seed, args.sbapp_dir,
                           args.expert_csv, args.training_csv)
        pts.to_parquet(plist, index=False)
    failed = asyncio.run(run(pts, out, list(range(a, b + 1)), args.concurrency, args.shards))
    # Always rewritten, so a clean re-run clears the record of an earlier failed one.
    (out / "failed_shards.json").write_text(json.dumps(failed, indent=1))
    if failed:
        print(f"{len(failed)} shard(s) FAILED (listed in {out / 'failed_shards.json'}); "
              "re-run to retry them", flush=True)
        sys.exit(1)
    print("all shards extracted", flush=True)


if __name__ == "__main__":
    main()
