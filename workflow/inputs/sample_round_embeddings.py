"""Extracts AlphaEarth 2017-2025 embeddings for one planned round of the adaptive national sample.

The point list comes from workflow/inputs/sample_round_plan.py (round 1) or
workflow/inputs/sample_round_raster_candidates.py (round 2). The script reuses the shard reader of
workflow/inputs/embeddings_extract.py (retry, balanced chunks). Shards are <out>/<year>_<tile>.parquet, so a rerun
skips finished shards. Each round has its own folder (sample2/r<round>), so a later round never collides with earlier
shards, and points already extracted in an earlier round or in sample/ are never in a later round's point list.
After a clean run the ledger rows of the round are marked "extracted". If shards fail, they are listed in
failed_shards.json and the script exits with an error; run it again to retry them.

Inputs:  data/extracted/aef/sample2/points_planned[_r<round>].parquet, ledger[_r<round>].parquet
Outputs: data/extracted/aef/sample2/r<round>/<year>_<tile>.parquet shards, points.parquet, failed_shards.json;
         the ledger, updated
Run:     pixi run python workflow/inputs/sample_round_embeddings.py --round 1
"""
from __future__ import annotations

import paths
import argparse
import asyncio
import json
import sys
from pathlib import Path

import pandas as pd

ex = paths.load_script("inputs/embeddings_extract.py", "ex04")

BASE = paths.EXTRACTED / "aef" / "sample2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--shards", type=int, default=6)
    args = ap.parse_args()
    out = BASE / f"r{args.round}"
    out.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.round == 1 else f"_r{args.round}"          # round 1 kept its original file names
    pts = pd.read_parquet(BASE / f"points_planned{sfx}.parquet")
    pts = pts.rename(columns={"block_key": "block"})
    pts["cell"] = ex.tile_keys(pts["lon"].to_numpy(), pts["lat"].to_numpy())
    pts.to_parquet(out / "points.parquet", index=False)
    failed = asyncio.run(ex.run(pts, out, list(range(2017, 2026)), args.concurrency, args.shards))
    (out / "failed_shards.json").write_text(json.dumps(failed, indent=1))
    if failed:
        print(f"{len(failed)} shard(s) FAILED; re-run to retry", flush=True)
        sys.exit(1)
    led = pd.read_parquet(BASE / f"ledger{sfx}.parquet")
    led.loc[led["round"] == args.round, "status"] = "extracted"
    led.to_parquet(BASE / f"ledger{sfx}.parquet", index=False)
    print("all shards extracted; ledger updated", flush=True)


if __name__ == "__main__":
    main()
