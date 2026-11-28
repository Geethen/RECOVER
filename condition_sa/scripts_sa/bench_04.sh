#!/usr/bin/env bash
# Time the 04 scoring loop on a sample of stands and write its raw tables.
# Usage: bench_04.sh <n_stands> <out_dir> [extra 04 args] ; set PROFILE=1 for cProfile.
set -euo pipefail
export CONDITION_ROOT="C:/Users/geethen.singh/projects/postdoc2/code/condition_sa"
export FORESTS_KARTLEGGING_GPKG="$CONDITION_ROOT/data/sa_stands.gpkg"
export SA_BENCH_STANDS="$1" SA_BENCH_OUT="$2"; shift 2
PY="/c/Users/geethen.singh/.pixi/envs/geo/python.exe"
cd "${PIPELINE_DIR:-$CONDITION_ROOT/pipeline}"
if [ "${PROFILE:-0}" = 1 ]; then
  "$PY" -m cProfile -o "$SA_BENCH_OUT.prof" scripts/04_condition.py --keep-cleared-donors --pool-by-type "" "$@"
else
  "$PY" -u scripts/04_condition.py --keep-cleared-donors --pool-by-type "" "$@"
fi
