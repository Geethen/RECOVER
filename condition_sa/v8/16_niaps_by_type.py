"""v8 16: NIAPS-flagged naturals moved to the bad end (13_niaps_bad.py), AUCs per thicket type."""
import importlib.util, json
import numpy as np, pandas as pd
import lib
from lib import metrics
spec = importlib.util.spec_from_file_location("nb", lib.HERE / "13_niaps_bad.py")
nb = importlib.util.module_from_spec(spec); spec.loader.exec_module(nb)
nb.N_RAND = 3
d = lib.Data(); n = len(d.plots)
Zq, xyq = d.probes()
fl = nb.flags(d.good["niaps"].to_numpy(), d.good["niaps_frac3"].to_numpy())
st = -d.good["iav"].to_numpy()
S = nb.score_rules(Zq, xyq, d.Zg, d.xy_g, d.Zb, d.xy_b, st, {"centre": fl["centre"]}, np.random.default_rng(lib.SEED))
rows = []
for name in ["baseline", "drop_centre", "move_centre", "S", "S+move_centre"]:
    v = S[name][:n]
    for g in ["all"] + sorted(set(d.efg)):
        m = np.ones(n, bool) if g == "all" else d.efg == g
        r = metrics(d.cls[m], v[m])
        rows.append({"rule": name, "type": g, **{k: round(r[k], 3) for k in ("auc_is", "auc_im", "auc_ms", "rho3")}})
df = pd.DataFrame(rows)
df.to_parquet(lib.HERE / "results" / "niaps_by_type.parquet")
pd.set_option("display.width", 200)
for k in ("auc_is", "auc_im", "auc_ms", "rho3"):
    print(k); print(df.pivot(index="rule", columns="type", values=k).loc[["baseline","drop_centre","move_centre","S","S+move_centre"]].to_string())
print({c: float(d.plots.loc[d.cls == c, "niaps"].fillna(0).mean()) for c in lib.CLS})
print(d.plots.assign(f=d.plots.niaps.fillna(0)).groupby(["efg","cls"]).f.mean().unstack().round(3))
