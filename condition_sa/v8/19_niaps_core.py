"""v8 19: core NIAPS points (all 9 cells of the 3x3 window flagged) as the bad end; thicket plots per type.

  A   core NIAPS among the thicket-block natural points -> bad; good = naturals that are not core
  A2  same, good = naturals with no NIAPS anywhere in 3x3 (clean)
  B   ALL core NIAPS points of the thicket blocks (any role: natural, abandoned, converted) -> bad
  C   all core NIAPS points nationally (national_points.parquet, every bioregion and role) -> bad
  C+  C plus B (deduplicated by pid)
each alone (replace the bad pool) and added to the converted pool.
"""
import importlib.util
import numpy as np, pandas as pd
import lib
from lib import EMB, metrics
def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
oc = load("12_other_cores.py", "oc")
d = lib.Data(); n = len(d.plots)
Zq, xyq = d.probes()
core = d.good["niaps_frac3"].to_numpy() > 1 - 1e-6
clean = d.good["niaps_frac3"].to_numpy() == 0
nat = d.P[d.P["set"] == "national"]
Pb = nat[nat["niaps_frac3"] > 1 - 1e-6]
N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
N = N.merge(pd.read_parquet(lib.HERE / "data" / "niaps_national.parquet")[["pid", "niaps_frac3"]], on="pid")
Nc = N[N["niaps_frac3"] > 1 - 1e-6]
Cc = pd.concat([Nc[["pid"] + EMB + ["x", "y"]], Pb[["pid"] + EMB + ["x", "y"]]]).drop_duplicates("pid")
print("core counts: good-in-thicket", int(core.sum()), "| thicket-block any role", len(Pb), "| national", len(Nc), "| union", len(Cc))
Zs = lambda df: (d.W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy())
ZB, xyB = Zs(Pb); ZC, xyC = Zs(Nc); ZU, xyU = Zs(Cc)
tp = lambda m: oc.topk(Zq, xyq, d.Zg[m], d.xy_g[m])
tt = lambda Z, xy: oc.topk(Zq, xyq, Z, xy)
ones = np.ones(len(d.Zg), bool)
tG, tGc, tGl = tp(ones), tp(~core), tp(clean)
tB, tF = tt(d.Zb, d.xy_b), tp(core)
tPb, tNc, tU = tt(ZB, xyB), tt(ZC, xyC), tt(ZU, xyU)
mk, dor = oc.mk, oc.dor
S = {"baseline: all natural vs converted": dor(mk(tG), mk(tB)),
     "A  good=non-core, bad=core natural": dor(mk(tGc), mk(tF)),
     "A2 good=clean, bad=core natural": dor(mk(tGl), mk(tF)),
     "B  good=non-core, bad=core any role (thicket blocks)": dor(mk(tGc), mk(tPb)),
     "C  good=non-core, bad=core national": dor(mk(tGc), mk(tNc)),
     "C+ good=non-core, bad=core national+thicket": dor(mk(tGc), mk(tU)),
     "A  + converted": dor(mk(tGc), mk(tB, tF)),
     "B  + converted": dor(mk(tGc), mk(tB, tPb)),
     "C+ + converted": dor(mk(tGc), mk(tB, tU))}
rows = []
for name, v in S.items():
    v = v[:n]
    for g in ["all"] + sorted(set(d.efg)):
        m = np.ones(n, bool) if g == "all" else d.efg == g
        r = metrics(d.cls[m], v[m])
        rows.append({"rule": name, "type": g, **{k: round(r[k], 3) for k in ("auc_is", "auc_im", "auc_ms", "rho3")}})
df = pd.DataFrame(rows); df.to_parquet(lib.HERE / "results" / "niaps_core.parquet")
pd.set_option("display.width", 220)
for k in ("auc_is", "auc_im", "auc_ms", "rho3"):
    print(k); print(df.pivot(index="rule", columns="type", values=k).loc[list(S)].to_string())
pf = d.plots["niaps_frac3"].to_numpy() == 1
print("plots with core NIAPS 3x3:", {c: round(float(pf[d.cls == c].mean()), 3) for c in lib.CLS})
