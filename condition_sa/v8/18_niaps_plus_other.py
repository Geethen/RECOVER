"""v8 18: bad = NIAPS-flagged naturals + other-bioregion naturals; good = unflagged naturals. Thicket plots per type."""
import importlib.util
import numpy as np, pandas as pd
import lib
from lib import EMB, metrics
def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
nb, oc = load("13_niaps_bad.py", "nb"), load("12_other_cores.py", "oc")
rng = np.random.default_rng(lib.SEED)
R, D, ids, tf = oc.core_grid(); adj = oc.adjacency(R, ids)
N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
N["core_km"] = oc.core_km(N, R, D, ids, tf)
oth = N[(N["role"] == "good") & (N["bioregion_id"] != 20)].reset_index(drop=True)
d = lib.Data(); n = len(d.plots)
Zq, xyq = d.probes()
Zo, xyo = d.W(oth[EMB].to_numpy(np.float32)), oth[["x", "y"]].to_numpy()
sel, _ = oc.select_other(20, d.Zg, oth, Zo, adj, rng)
f = nb.flags(d.good["niaps"].to_numpy(), d.good["niaps_frac3"].to_numpy())["centre"]
tp = lambda m: oc.topk(Zq, xyq, d.Zg[m], d.xy_g[m])
to = lambda k: oc.topk(Zq, xyq, Zo[sel[k]], xyo[sel[k]])
tG_all, tG_un, tF, tB = tp(np.ones(len(d.Zg), bool)), tp(~f), tp(f), oc.topk(Zq, xyq, d.Zb, d.xy_b)
mk, dor = oc.mk, oc.dor
S = {"baseline: all natural vs converted": dor(mk(tG_all), mk(tB)),
     "unflagged vs NIAPS + other(any depth)": dor(mk(tG_un), mk(tF, to("D0_all"))),
     "unflagged vs NIAPS + other(>=10 km)": dor(mk(tG_un), mk(tF, to("D10_all"))),
     "unflagged vs NIAPS + other(>=10 km, adjacent)": dor(mk(tG_un), mk(tF, to("D10_adj"))),
     "unflagged vs other(>=10 km) only": dor(mk(tG_un), mk(to("D10_all"))),
     "unflagged vs converted + NIAPS + other(>=10 km)": dor(mk(tG_un), mk(tB, tF, to("D10_all")))}
rows = []
for name, v in S.items():
    v = v[:n]
    for g in ["all"] + sorted(set(d.efg)):
        m = np.ones(n, bool) if g == "all" else d.efg == g
        r = metrics(d.cls[m], v[m])
        rows.append({"rule": name, "type": g, **{k: round(r[k], 3) for k in ("auc_is", "auc_im", "auc_ms", "rho3")}})
df = pd.DataFrame(rows); df.to_parquet(lib.HERE / "results" / "niaps_plus_other.parquet")
pd.set_option("display.width", 220)
for k in ("auc_is", "auc_im", "auc_ms", "rho3"):
    print(k); print(df.pivot(index="rule", columns="type", values=k).loc[list(S)].to_string())
