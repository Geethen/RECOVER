#!/usr/bin/env bash
# Re-extracted tiles -> every paper output (2026-10-18). Each step resumes / skips finished shards.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/c/Users/geethen.singh/projects/RECOVER/.venv/Scripts/python.exe
L=v8/logs
# $PY -u national/19_fill_failed_tiles.py                                   > national/logs/logs_19b.log 2>&1
pixi run python -u national/20_fill_points.py                             > national/logs/logs_20.log 2>&1
pixi run python -u national/15_extract_abandoned.py --years 2022,2025 --points points_fill.parquet --tag fill_ \
                                                                          > national/logs/15_fill.log 2>&1
pixi run python -u v8/30_trajectory_gpp_svh.py                            > $L/logs_30_fill.log 2>&1
pixi run python -u v8/50_trajectory_hamed_rao.py                          > $L/logs_50_fill.log 2>&1
pixi run python -u v8/41_v8_local.py 2022 2025                            > $L/logs_41_fill.log 2>&1
V8_NO_NIAPS=1 pixi run python -u v8/41_v8_local.py 2022 2025              > $L/logs_41_noniaps_fill.log 2>&1
V8_ALL_NATURALS=1 pixi run python -u v8/41_v8_local.py 2022               > $L/logs_41_allnat.log 2>&1
for s in 42_paper_matrix 43_paper_checks 49_paper_robustness 51_paper_population 52_niaps_window_test \
         44_paper_figures 46_paper_workflow 47_paper_supp 48_paper_fig1_combined; do
  pixi run python -u v8/$s.py > $L/logs_${s}_fill.log 2>&1
done
echo "all done"
