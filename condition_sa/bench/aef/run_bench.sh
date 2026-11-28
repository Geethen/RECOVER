#!/usr/bin/env bash
# Cold GDAL-vs-loader shard benchmark, same 3 (tile, year) shards both ways.
# Each combination runs in its own process with its own fresh scratch
# CONDITION_ROOT under bench/aef/_scratch/, so neither the OS-level rasterio
# VSI_CACHE nor the loader's on-disk manifest cache carries over between runs.
# Nothing under condition_sa/outputs or condition_sa/data/cache is read for
# writing, and the real aef_index.parquet is copied in locally rather than
# re-downloaded.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/../../.venv-aef/Scripts/python.exe"
RESULTS="$HERE/results"
SCRATCH="$HERE/_scratch"
mkdir -p "$RESULTS"
export AEF_LOADER_PATH="P:/154001_nyvest/landcover_Geethen/aef_loader_plus"

TIMINGS="$RESULTS/timings.jsonl"
: > "$TIMINGS"

run_one () {
  local backend="$1" size="$2" year="$3" tile_id="$4"
  local scratch="$SCRATCH/${backend}_${size}"
  local out="$RESULTS/${backend}_${size}.parquet"
  rm -rf "$scratch"
  echo "=== $backend $size (year=$year tile=$tile_id) ===" >&2
  "$PY" "$HERE/bench_shard.py" --backend "$backend" --year "$year" \
      --tile-id "$tile_id" --scratch-root "$scratch" --out "$out" \
      | tee -a "$TIMINGS"
}

# small=9,176px, medium=22,304px, large=1,305,898px -- same three shards for
# both backends, picked from logs/02_extract_embeddings.log.
run_one gdal   small  2017 x8121p0qtb9yyoam3-0000008192-0000008192
run_one loader small  2017 x8121p0qtb9yyoam3-0000008192-0000008192
run_one gdal   medium 2018 xvet7kl93a4u7flz0-0000008192-0000000000
run_one loader medium 2018 xvet7kl93a4u7flz0-0000008192-0000000000
run_one gdal   large  2017 x8121p0qtb9yyoam3-0000000000-0000008192
run_one loader large  2017 x8121p0qtb9yyoam3-0000000000-0000008192

echo "done -- see $TIMINGS" >&2
