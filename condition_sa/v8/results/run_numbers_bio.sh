#!/bin/sh
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_numbers_bio.log
for s in 51_paper_population 61_ecology_summaries 63_drivers 69_update_values 71_table_s1 73_trend_within_bioregion 76_expert_on_oldfields 47_paper_supp 44_paper_figures 60_paper_fig_example; do
 echo "=== $s start $(date)" >> $L; PYTHONIOENCODING=utf-8 pixi run python v8/$s.py >> $L 2>&1; echo "=== $s exit $? $(date)" >> $L
done
