#!/usr/bin/env bash
# Run one pipeline step with the SA env vars set, tee to condition_sa/logs/.
# Usage: run_stage.sh <script.py> [args...]
set -euo pipefail
export CONDITION_ROOT="C:/Users/geethen.singh/projects/postdoc2/code/condition_sa"
export FORESTS_KARTLEGGING_GPKG="C:/Users/geethen.singh/projects/postdoc2/code/condition_sa/data/sa_stands.gpkg"
PY="/c/Users/geethen.singh/.pixi/envs/geo/python.exe"
cd "$CONDITION_ROOT/pipeline"
SCRIPT="$1"; shift
NAME="${SCRIPT%.py}"
"$PY" -u "scripts/$SCRIPT" "$@" 2>&1 | tee "$CONDITION_ROOT/logs/${NAME}.log"
