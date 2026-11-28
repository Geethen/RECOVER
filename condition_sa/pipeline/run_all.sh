#!/usr/bin/env bash
# The whole deployed pipeline, in order, from an empty checkout to the products.
#
#   ./run_all.sh                     # everything, into this directory
#   PY=/path/to/python ./run_all.sh  # a different interpreter
#   CONDITION_ROOT=/somewhere ./run_all.sh   # read/write data+outputs elsewhere
#   EE_PROJECT=my-ee-project ./run_all.sh    # enable the Hansen calibration step
#
# Roughly 30 minutes of wall clock and ~50 GB of network reads on a first run.
# Every step is resumable: the two download steps shard by (tile, year) and skip
# what is already in data/cache/, so an interrupted run is restarted, not redone.
#
# Fails fast. A step that exits non-zero stops the run, because every later step
# consumes the previous one's table and a missing input would otherwise surface
# as an empty result rather than as an error.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/.pixi/envs/geo/bin/python}"
export CONDITION_ROOT="${CONDITION_ROOT:-$HERE}"

LOGS="$CONDITION_ROOT/logs"
mkdir -p "$LOGS"
STAMP="$(date +%Y%m%d_%H%M%S)"

run () {
    local script="$1"; shift
    local name="${script%.py}"
    printf '\n\033[1m=== %s %s\033[0m\n' "$name" "$*"
    "$PY" "$HERE/scripts/$script" "$@" 2>&1 | tee "$LOGS/${STAMP}_${name}.log"
}

echo "python       : $PY"
echo "code         : $HERE"
echo "data/outputs : $CONDITION_ROOT"
echo "logs         : $LOGS/${STAMP}_*.log"

# --- stage A: inputs and plan -------------------------------------------------
run 00_build_polygons.py
run 01_plan_reads.py

# --- stage B: embeddings ------------------------------------------------------
run 02_extract_embeddings.py --workers 6
run 02b_membership.py
run 02c_plan_bad_pool.py
run 02d_extract_bad_pool.py --workers 6

# --- stage C: the independent disturbance reference (optional, needs EE) -------
# Without it 03_trajectory.py falls back to the Mann-Kendall p-value rule and
# says so in its output. The trajectory classes are then uncalibrated: they have
# no stated false-positive rate. Everything else is unaffected.
if [ -n "${EE_PROJECT:-}" ] && "$PY" -c "import ee" >/dev/null 2>&1; then
    run 02e_hansen_reference.py --project "$EE_PROJECT"
else
    echo
    echo "SKIPPING 02e_hansen_reference: set EE_PROJECT and install earthengine-api"
    echo "to calibrate the trajectory gate. Falling back to the p-value rule."
fi

# --- stage D: the two scientific steps ---------------------------------------
run 03_trajectory.py          # STEP 1 -- which way is the stand moving?
run 03b_cv_folds.py           # knndm folds every held-out number is built on
run 04_condition.py           # STEP 2 -- where has it arrived?

# --- stage E: validation and products ----------------------------------------
run 05_validate.py
run 06_rasterize.py
run 07_package.py
run 08_report_data.py

printf '\n\033[1mdone.\033[0m products:\n'
echo "  $CONDITION_ROOT/outputs/condition_results.gpkg      one file for QGIS"
echo "  $CONDITION_ROOT/outputs/tif/                        66 GeoTIFFs + .vrt"
echo "  $CONDITION_ROOT/outputs/report/condition_report.html"
echo "  $CONDITION_ROOT/outputs/data/                       every table"
