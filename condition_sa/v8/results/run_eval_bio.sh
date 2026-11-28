#!/bin/sh
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_eval_bio.log
for s in 27_expert_years 35_hcas 45_paper_fig5; do
 echo "=== $s start $(date)" >> $L; PYTHONIOENCODING=utf-8 pixi run python v8/$s.py >> $L 2>&1; echo "=== $s exit $? $(date)" >> $L
done
