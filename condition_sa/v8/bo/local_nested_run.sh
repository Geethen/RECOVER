#!/bin/sh
# Local nested tuning (2026-11-10): the 5 fold tables (each outer fold's bioregion pick) + the full-data table.
cd "$(dirname "$0")/../.." || exit 1
python - <<'PY' > v8/bo/runs/local_nested_params.txt
import json
r = json.load(open("v8/bo/runs/nested_final/report.json"))
for f in r["folds"]:
    print(f"fold{f['fold']}\t" + json.dumps({k: v for k, v in f["nested"]["params"].items() if k not in ("thr", "excl_km")}))
p = json.load(open("v8/bo/runs/nested_final/final_snapped.json"))["params"]
print("full\t" + json.dumps({k: v for k, v in p.items() if k not in ("thr", "excl_km")}))
PY
while IFS="$(printf '\t')" read -r name params; do
  pixi run --as-is python v8/bo/local_nested_eval.py "$name" "$params" || echo "FAILED $name"
done < v8/bo/runs/local_nested_params.txt
pixi run --as-is python v8/bo/local_nested_select.py
