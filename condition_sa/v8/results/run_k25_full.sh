#!/bin/sh
# 2026-11-22 (user): deployed setting changed to deploy.CONFIG "v3_k25" (nested_v3 run, 4th on invaded AUC +
# decisive share): k 25, shrink .625, cut .05, old-field rule 2 km, power mean p -10, adjacent >= 28.5 km,
# embedding neighbours, pools >= 35, invaded never references. Bioregions 30 and 76 reported again (2 km rule).
# Relaunched 2026-11-22 after un-skipping 30/76 (main 2022 shards of the first launch deleted). Old outputs: results/archive_pre_k25_2026-11-22/.
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_k25_full.log
A=v8/results/archive_pre_k25_2026-11-22
# archive done once on 2026-11-22 11:20 (first launch); not repeated on relaunch
step() { echo "=== $1 start $(date)" >> $L; env PYTHONIOENCODING=utf-8 $2 pixi run python v8/$1.py $3 >> $L 2>&1; echo "=== $1 $2 exit $? $(date)" >> $L; }
# 1. deployed run, 2022 only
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
# 76 and 30 reported since 2026-11-22 (deploy.SKIP): no patch_reported_76
# 3. hybrid scope + final products
step 57_hybrid_scope
step 37_v8_final "" 2022
# 4. numbers
for s in 51_paper_population 61_ecology_summaries 63_drivers 69_update_values 71_table_s1 73_trend_within_bioregion \
         76_expert_on_oldfields 47_paper_supp 44_paper_figures 60_paper_fig_example; do step $s; done
# 5. sensitivity
for s in 64_no_oldfield_rule 75_extra_sensitivity 76_near_scope 70_national_sensitivity 72_supp_tables_md; do step $s; done
# 6. evaluation + checks at the new setting
for s in 27_expert_years 35_hcas 74_decision_checks 79_s3_thicket_deployed 80_lowest_subscore 82_spline_invariance; do step $s; done
# 7. figures (Fig 5a/7a is redone separately from the nested_v3 outer folds)
for s in 44_paper_figures 47_paper_supp 60_paper_fig_example 63_drivers 77_figS_reference_selection 53_paper_workflow_v2; do step $s; done
# 8. EFG units
step 59_efg_units
echo "=== ALL DONE $(date)" >> $L
