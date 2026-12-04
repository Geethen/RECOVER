"""Expert points and training plots, 2022, deployed thicket model: m_ref and m_con per pool (decomposition of the DoR)."""
import sys, time, json
sys.path.insert(0, r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8")
import numpy as np, pandas as pd
import deploy, lib
from lib import EMB
t0 = time.time(); y, B = 2022, 20
T = pd.read_parquet(lib.HERE / "data" / "test_points.parquet")[["pid", "consensus", "efg", "x", "y"]].assign(set="test")
P = pd.read_parquet(lib.HERE / "data" / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
P = P[P["set"] == "plot"].rename(columns={"cls": "consensus"}).assign(set="train")
q = pd.concat([T, P], ignore_index=True).merge(pd.read_parquet(lib.HERE / "data" / f"emb_{y}.parquet"), on="pid", how="inner")
m = deploy.build(deploy.national(y), B, y)
print("model built", round(time.time() - t0), "s", m.info if hasattr(m, "info") else "", flush=True)
Zq = np.ascontiguousarray(m.whiten(q[EMB].to_numpy(np.float32)), np.float32); xy = q[["x", "y"]].to_numpy(float)
out = q.drop(columns=EMB).copy()
out["m_ref"] = deploy.knn_mean(Zq, xy, m.pools["good"])
for t in deploy.TERMS:
    if t in m.pools:
        out[f"m_{t}"] = deploy.knn_mean(Zq, xy, m.pools[t])
dor, terms, mG = deploy.score(m, q[EMB].to_numpy(np.float32), xy, parts=True)
out["dor"] = dor
for t, v in terms.items(): out[f"dor_{t}"] = v
print("check m_ref == mG:", float(np.nanmax(np.abs(out.m_ref - mG))), "terms", list(terms), flush=True)
out.to_parquet(sys.argv[1], index=False)
print("done", round(time.time() - t0), "s", len(out))
