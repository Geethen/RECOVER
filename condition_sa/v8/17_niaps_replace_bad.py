"""v8 17: bad pool REPLACED by NIAPS-flagged naturals (no converted points), thicket plots per type."""
import importlib.util
import numpy as np, pandas as pd
import lib
from lib import metrics
spec = importlib.util.spec_from_file_location("nb", lib.HERE / "13_niaps_bad.py")
nb = importlib.util.module_from_spec(spec); spec.loader.exec_module(nb)
oc = nb.oc
d = lib.Data(); n = len(d.plots)
Zq, xyq = d.probes()
f = nb.flags(d.good["niaps"].to_numpy(), d.good["niaps_frac3"].to_numpy())["centre"]
tp = lambda m: oc.topk(Zq, xyq, d.Zg[m], d.xy_g[m])
all_ = np.ones(len(d.Zg), bool)
tB, tF = oc.topk(Zq, xyq, d.Zb, d.xy_b), tp(f)
S = {"baseline (conv bad)": oc.dor(oc.mk(tp(all_)), oc.mk(tB)),
     "bad = NIAPS only, good = all": oc.dor(oc.mk(tp(all_)), oc.mk(tF)),
     "bad = NIAPS only, good = unflagged": oc.dor(oc.mk(tp(~f)), oc.mk(tF))}
rows = []
for name, v in S.items():
    v = v[:n]
    for g in ["all"] + sorted(set(d.efg)):
        m = np.ones(n, bool) if g == "all" else d.efg == g
        r = metrics(d.cls[m], v[m])
        rows.append({"rule": name, "type": g, **{k: round(r[k], 3) for k in ("auc_is", "auc_im", "auc_ms", "rho3")}})
df = pd.DataFrame(rows); df.to_parquet(lib.HERE / "results" / "niaps_replace_bad.parquet")
for k in ("auc_is", "auc_im", "auc_ms", "rho3"):
    print(k); print(df.pivot(index="rule", columns="type", values=k).to_string())
