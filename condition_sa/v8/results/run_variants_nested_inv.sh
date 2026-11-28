#!/bin/sh
# 2026-11-12: robustness variants of 41_ under deploy CONFIG nested_inv (k 35 / k_local 35), 2022 only.
cd /c/Users/geethen.singh/projects/postdoc2/code/condition_sa
L=v8/results/run41_variants_nested_inv.log
run() { echo "=== $1 start $(date)" >> $L; env $2 pixi run python v8/41_v8_local.py 2022 >> $L 2>&1; echo "=== $1 exit $? $(date)" >> $L; }
run allnat "V8_ALL_NATURALS=1"
run noold "V8_NO_OLDRULE=1"
run noold_allnat "V8_NO_OLDRULE=1 V8_ALL_NATURALS=1"
run noadj "V8_NOADJ=1"
run cut010 "V8_CUT=0.01"
run cut020 "V8_CUT=0.02"
run invref "V8_INV_REF=1"
run near "V8_NEAR=1"
