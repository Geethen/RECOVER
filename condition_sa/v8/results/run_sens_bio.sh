#!/bin/sh
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_sens_bio.log
for s in 64_no_oldfield_rule 75_extra_sensitivity 76_near_scope 70_national_sensitivity 72_supp_tables_md; do
 echo "=== $s start $(date)" >> $L; PYTHONIOENCODING=utf-8 pixi run python v8/$s.py >> $L 2>&1; echo "=== $s exit $? $(date)" >> $L
done
