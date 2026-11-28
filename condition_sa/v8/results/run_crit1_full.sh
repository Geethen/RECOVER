#!/bin/sh
# 2026-11-16: full reprocessing after the criterion-1 fix (national/23_ + 24_: roles in national_points_v3.parquet).
# Deployed config unchanged: nested_inv (k 35, shrink .525, cut .05, old 3 km, mean, adj 8.25, invaded never refs).
# Old outputs archived in results/archive_pre_crit1_2026-11-16/.
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_crit1_full.log
step() { echo "=== $1 start $(date)" >> $L; env PYTHONIOENCODING=utf-8 $2 pixi run python v8/$1.py $3 >> $L 2>&1; echo "=== $1 $2 exit $? $(date)" >> $L; }

# 1. deployed run, 2022 only (2025 no longer reported; user 16 Nov). 2025 pixel shards in v8_local/ are the
#    pre-fix ones copied back from the archive so 57/61/44/60 still run; their 2025 columns are stale and unreported.
step 41_v8_local "" 2022
# 2. robustness variants, 2022
step 41_v8_local "V8_ALL_NATURALS=1" 2022
step 41_v8_local "V8_NO_OLDRULE=1" 2022
step 41_v8_local "V8_NO_OLDRULE=1 V8_ALL_NATURALS=1" 2022
step 41_v8_local "V8_NOADJ=1" 2022
step 41_v8_local "V8_CUT=0.01" 2022
step 41_v8_local "V8_CUT=0.02" 2022
step 41_v8_local "V8_INV_REF=1" 2022
step 41_v8_local "V8_NEAR=1" 2022
# 3. hybrid scope + final products
step 57_hybrid_scope
step 37_v8_final "" 2022
# 4. numbers
for s in 51_paper_population 61_ecology_summaries 63_drivers 69_update_values 71_table_s1 73_trend_within_bioregion \
         76_expert_on_oldfields 47_paper_supp 44_paper_figures 60_paper_fig_example; do step $s; done
# 5. sensitivity
for s in 64_no_oldfield_rule 75_extra_sensitivity 76_near_scope 70_national_sensitivity 72_supp_tables_md; do step $s; done
# 6. evaluation
for s in 27_expert_years 35_hcas 45_paper_fig5; do step $s; done
# 7. Fig 5a evaluation (optenv), then tables/figures that read it
echo "=== fig5a_eval start $(date)" >> $L
(cd v8/bo/optenv && PYTHONIOENCODING=utf-8 pixi run python ../fig5a_eval.py) >> $L 2>&1
echo "=== fig5a_eval exit $? $(date)" >> $L
for s in 45_paper_fig5 71_table_s1 72_supp_tables_md; do step $s; done
# 8. figures
for s in 44_paper_figures 47_paper_supp 60_paper_fig_example 63_drivers 77_figS_reference_selection; do step $s; done
# 9. EFG units
step 59_efg_units
echo "=== ALL DONE $(date)" >> $L
