"""Splits the thicket condition score (DoR) into its parts and asks which part ranks the expert classes.

Probes: the independent expert-consensus test points and the SBAPP random-forest training plots, with the 2022
embedding. The Albany Thicket (bioregion 20) model of `common/scorer.py` is built from the national 2022 sample with
the deployed settings. For every probe the script stores the mean cosine distance to the k nearest points of the
reference pool (m_ref) and of each contrast pool (m_conv, m_adj, m_niaps), the DoR and its sub-scores. The DoR is
checked against results/expert_years_scores.parquet (2022) when that file exists.
The summary gives, for each quantity, M (mean over the three thicket types of the three class-pair AUCs, so 0.5 means
no ranking and below 0.5 means a reversed order), a 95% interval from 300 bootstrap resamples of 10 km cells
(seed 1), the Spearman correlation with the expert class and the median by class.

Inputs: data/points/test_points.parquet, points.parquet, emb_2022.parquet, and the national sample that
  scorer.national loads (data/points/); results/expert_years_scores.parquet (optional, for the check).
Outputs: results/expert_decomp/expert_dist_2022.parquet, results/expert_decomp/summary.txt
Run: pixi run python workflow/evaluation/expert_decomposition.py
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import paths
import scorer
from shared import EMB

YEAR, B = 2022, 20
OUT = paths.RESULTS / "expert_decomp"
OUT.mkdir(parents=True, exist_ok=True)

# ---- distances and DoR parts for every probe
t0 = time.time()
T = pd.read_parquet(paths.POINTS / "test_points.parquet")[["pid", "consensus", "efg", "x", "y"]].assign(set="test")
P = pd.read_parquet(paths.POINTS / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
P = P[P["set"] == "plot"].rename(columns={"cls": "consensus"}).assign(set="train")
q = pd.concat([T, P], ignore_index=True).merge(pd.read_parquet(paths.POINTS / f"emb_{YEAR}.parquet"), on="pid", how="inner")
m = scorer.build(scorer.national(YEAR), B, YEAR)
print("model built", round(time.time() - t0), "s", m.info if hasattr(m, "info") else "", flush=True)
Zq = np.ascontiguousarray(m.whiten(q[EMB].to_numpy(np.float32)), np.float32)
xy = q[["x", "y"]].to_numpy(float)
out = q.drop(columns=EMB).copy()
out["m_ref"] = scorer.knn_mean(Zq, xy, m.pools["good"])
for t in scorer.TERMS:
    if t in m.pools:
        out[f"m_{t}"] = scorer.knn_mean(Zq, xy, m.pools[t])
dor, terms, mG = scorer.score(m, q[EMB].to_numpy(np.float32), xy, parts=True)
out["dor"] = dor
for t, v in terms.items():
    out[f"dor_{t}"] = v
print("check m_ref == mG:", float(np.nanmax(np.abs(out.m_ref - mG))), "terms", list(terms), flush=True)
out.to_parquet(OUT / "expert_dist_2022.parquet", index=False)
print("distances written", round(time.time() - t0), "s", len(out), flush=True)

# ---- summary
lines = []


def say(s=""):
    lines.append(s)
    print(s)


stored = paths.RESULTS / "expert_years_scores.parquet"
if stored.exists():
    old = pd.read_parquet(stored).query("year==2022")
    chk = out.merge(old[["pid", "set", "dor"]], on=["pid", "set"], suffixes=("", "_old"))
    say(f"max |dor - stored dor|: {float((chk.dor - chk.dor_old).abs().max())} {len(chk)}")

d = out
ORD = {"severe": 0, "moderate": 1, "intact": 2}
d = d[d.consensus.isin(ORD) & d.efg.isin(["AridThicket", "MesicThicket", "ValleyThicket"])].copy()
d["cls_o"] = d.consensus.map(ORD)
d["neg_m_ref"] = -d.m_ref
cols = [("dor", "DoR"), ("neg_m_ref", "Reference distance (lower = better, sign flipped)"), ("m_conv", "Distance to converted pool"),
        ("m_adj", "Distance to adjacent-bioregion pool"), ("m_niaps", "Distance to invaded pool"),
        ("dor_conv", "Converted sub-score"), ("dor_adj", "Adjacent sub-score"), ("dor_niaps", "Invaded sub-score")]


def M(x, c):
    ms = []
    for _, g in x.groupby("efg"):
        a = [roc_auc_score(g[g.cls_o.isin([lo, hi])].cls_o == hi, g[g.cls_o.isin([lo, hi])][c]) for lo, hi in [(0, 1), (0, 2), (1, 2)]]
        ms.append(np.mean(a))
    return np.mean(ms)


rng = np.random.default_rng(1)
for st in ["test", "train"]:
    x = d[d.set == st].copy()
    x["cell"] = (x.x // 10000).astype(int).astype(str) + "_" + (x.y // 10000).astype(int).astype(str)
    cells = x.cell.unique()
    grp = {c: g for c, g in x.groupby("cell")}
    boots = [pd.concat([grp[c] for c in rng.choice(cells, len(cells))]) for _ in range(300)]
    say(f"\n== {st} (n={len(x)}, {len(cells)} 10-km cells)")
    for c, lab in cols:
        b = [M(bb, c) for bb in boots]
        r = spearmanr(x.cls_o, x[c]).statistic
        med = x.groupby("cls_o")[c].median().round(3).tolist()
        say(f"{lab:52s} M={M(x, c):.3f} ({np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f})  rho={r:+.2f}  med sev/mod/int={med}")
    say("Spearman among raw distances:\n" + str(x[["m_ref", "m_conv", "m_adj", "m_niaps"]].corr("spearman").round(2)))
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("done", round(time.time() - t0), "s")
