#!/bin/sh
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run_allnat_57_37.log
echo "=== allnat start $(date)" >> $L; V8_ALL_NATURALS=1 pixi run python v8/41_v8_local.py 2022 >> $L 2>&1; echo "=== allnat exit $? $(date)" >> $L
echo "=== 57 start $(date)" >> $L; pixi run python v8/57_hybrid_scope.py > v8/results/run57_nested_inv_k35.log 2>&1; echo "=== 57 exit $? $(date)" >> $L
echo "=== 37 start $(date)" >> $L; pixi run python v8/37_v8_final.py 2025 2022 > v8/results/run37_nested_inv_k35.log 2>&1; echo "=== 37 exit $? $(date)" >> $L
