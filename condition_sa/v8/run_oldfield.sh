#!/usr/bin/env bash
# Reference pool > 3 km from every old field + MIN_STABLE 25 + rule-3 bioregions reported (2026-10-24):
# every paper output again. Old outputs: v8/results/_pre_oldfield_2026-10-24/, v8/figures/_pre_oldfield_2026-10-24/.
set -euo pipefail
cd "$(dirname "$0")/.."
L=v8/logs
run() { echo "$(date +%H:%M) start $1"; shift; "$@"; }
run 41      pixi run python -u v8/41_v8_local.py 2022 2025                        > $L/logs_41_oldfield.log 2>&1
run 41an    env V8_ALL_NATURALS=1 pixi run python -u v8/41_v8_local.py 2022       > $L/logs_41_allnat_oldfield.log 2>&1
run 25      env V8_SUFFIX=_v3 V8_TAG=_reference_unoptimised pixi run python -u v8/25_deploy_all_bioregions.py > $L/logs_25_oldfield.log 2>&1
run 27      pixi run python -u v8/27_expert_years.py                              > $L/logs_27_oldfield.log 2>&1
run 17      pixi run python -u national/17_rank_rf_vs_v8.py                       > $L/logs_17_oldfield.log 2>&1
run 35      pixi run python -u v8/35_hcas.py 2025                                 > $L/logs_35_oldfield.log 2>&1
for s in 42_paper_matrix 43_paper_checks 49_paper_robustness 51_paper_population 52_niaps_window_test \
         56_persistence_benchmark 57_hybrid_scope 44_paper_figures 45_paper_fig5 47_paper_supp; do
  run $s pixi run python -u v8/$s.py > $L/logs_${s}_oldfield.log 2>&1
done
run 55      env V8_SUFFIX=_v3 pixi run python -u v8/55_aggregation_cv.py          > $L/logs_55_oldfield.log 2>&1
echo "$(date +%H:%M) all done"
