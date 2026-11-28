#!/bin/sh
# 2026-11-17: resume run_skip76.sh from 72_ (the shell stopped at 16:12 when the previous session ended)
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_skip76.log
step() { echo "=== $1 start $(date)" >> $L; env PYTHONIOENCODING=utf-8 $2 pixi run python v8/$1.py $3 >> $L 2>&1; echo "=== $1 $2 exit $? $(date)" >> $L; }
echo "=== RESUME $(date)" >> $L
for s in 72_supp_tables_md 44_paper_figures 47_paper_supp 60_paper_fig_example 63_drivers 77_figS_reference_selection 59_efg_units; do step $s; done
echo "=== ALL DONE $(date)" >> $L
