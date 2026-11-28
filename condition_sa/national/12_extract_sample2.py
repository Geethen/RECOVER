"""Extract AlphaEarth 2017-2025 embeddings for the planned round of sample2 (11_plan_sample2.py).

Reuses 04_extract_aef.py's shard reader (retry, balanced chunks). Shards are
<out>/<year>_<tile>.parquet, so a re-run skips finished shards (resumable). Each round gets its own
folder (sample2/r<round>), so a later round never collides with earlier shards, and points already
extracted in an earlier round or in sample/ are never in a later round's point list.
After a clean run the ledger rows of the round are marked "extracted".

Run:  pixi run python national/12_extract_sample2.py --round 1
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ex04", HERE / "04_extract_aef.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

BASE = HERE / "data" / "aef" / "sample2"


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
