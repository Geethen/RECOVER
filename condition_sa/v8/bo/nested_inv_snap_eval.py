import sys, json
sys.path.insert(0, r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8\bo")
import numpy as np, nested_eval_fast as nf
pk = json.load(open(sys.argv[1]))["snapped"]
r = nf.evaluate({k: pk[k] for k in ("k","shrink","cut","old_km","agg_t","adj_km")} | {"thr": False, "no_inv_ref": True})
r["source"] = "inv_snapped"
open(sys.argv[2], "w").write(json.dumps(r, default=float))
print("seconds", r["seconds"])
