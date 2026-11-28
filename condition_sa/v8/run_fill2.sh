#!/usr/bin/env bash
# Round-2 re-extracted tiles (Limpopo, former Transkei; 2026-10-25) -> every paper output again.
# The new old-field pixels move the 3 km old-field rule of the reference pool (58_), so every pixel is rescored:
# the previous score shards and small results are kept in v8/results/_pre_fill2_2026-10-25/.
set -euo pipefail
cd "$(dirname "$0")/.."
L=v8/logs
B=v8/results/_pre_fill2_2026-10-25
run() { echo "$(date +%H:%M) start $1"; shift; "$@"; }
mkdir -p $B v8/figures/_pre_fill2_2026-10-25
cp v8/results/*.json v8/results/*.csv $B/ 2>/dev/null || true
cp v8/figures/paper/* v8/figures/_pre_fill2_2026-10-25/
run 20c     pixi run python -u national/20c_fill_points_r2.py                    > national/logs/logs_20c.log 2>&1
run 15      pixi run python -u national/15_extract_abandoned.py --years 2022,2025 --points points_fill2.parquet --tag fill2_ \
                                                                                 > national/logs/15_fill2.log 2>&1
(pixi run -e gee python -u v8/63a_driver_covariates.py > $L/logs_63a_fill2.log 2>&1 &)
run 58      pixi run python -u v8/58_old_field_distance.py                        > $L/logs_58_fill2.log 2>&1
run 30      pixi run python -u v8/30_trajectory_gpp_svh.py                        > $L/logs_30_fill2.log 2>&1
run 50      pixi run python -u v8/50_trajectory_hamed_rao.py                      > $L/logs_50_fill2.log 2>&1
for d in v8_local v8_local_noniaps v8_local_allnat; do
  [ -d v8/results/$d ] && mv v8/results/$d $B/$d
done
run 41      pixi run python -u v8/41_v8_local.py 2022 2025                        > $L/logs_41_fill2.log 2>&1
run 41an    env V8_ALL_NATURALS=1 pixi run python -u v8/41_v8_local.py 2022       > $L/logs_41_allnat_fill2.log 2>&1
run 25      env V8_SUFFIX=_v3 V8_TAG=_reference_unoptimised pixi run python -u v8/25_deploy_all_bioregions.py > $L/logs_25_fill2.log 2>&1
run 27      pixi run python -u v8/27_expert_years.py                              > $L/logs_27_fill2.log 2>&1
run 17      pixi run python -u national/17_rank_rf_vs_v8.py                       > $L/logs_17_fill2.log 2>&1
run 35      pixi run python -u v8/35_hcas.py 2025                                 > $L/logs_35_fill2.log 2>&1
for s in 42_paper_matrix 43_paper_checks 49_paper_robustness 51_paper_population 52_niaps_window_test \
         56_persistence_benchmark 57_hybrid_scope 44_paper_figures 45_paper_fig5 47_paper_supp 59_efg_units \
         61_ecology_summaries 62_contrast_separation 60_paper_fig_example; do
  run $s pixi run python -u v8/$s.py > $L/logs_${s}_fill2.log 2>&1
done
run 55      env V8_SUFFIX=_v3 pixi run python -u v8/55_aggregation_cv.py          > $L/logs_55_fill2.log 2>&1
run 63      pixi run python -u v8/63_drivers.py > $L/logs_63_drivers_fill2.log 2>&1 || echo "63 failed"
echo "$(date +%H:%M) all done"
