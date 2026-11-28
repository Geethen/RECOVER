"""v8 22: stable-vegetation threshold calibrated on cropland inter-annual change.

Instead of "top 25% least variable naturals", the cut is read off the converted points'
own distribution: a natural point is STABLE if it is less variable than the p-th
percentile of cropland (cultivated_test) points; an UNSTABLE natural (bad end) is one as
variable as cropland above its q-th percentile. Cropland is the reference for what
"managed / cycling vegetation" looks like, so the threshold has a meaning ("quieter than
98% of cropland") that does not depend on how many naturals the bioregion has.
Grid: measure {iav, iav_detr} x p_good {2,5,10,25} x q_bad {none, 5, 25, 50} x bad set
{conv | conv+adjacent bioregions | conv+NIAPS core+adjacent (weights)}.
Same protocol as 20/21 (train-plot selection, nested folds, expert test points scored once).
Output: v8/results/crop_calibrated.json, crop_calibrated_candidates.parquet
"""
import importlib.util, json, itertools
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import lib
from lib import EMB

def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
a2 = load("21_autoresearch2.py", "a2"); a1 = a2.a1; oc = a2.oc
dor, mk_k, Evaluator, TYPES, PAIRS = a2.dor, a2.mk_k, a2.Evaluator, a2.TYPES, a2.PAIRS
d, n, cls, efg, xyq, tg0, tu0, tb = a2.build()
T = a1.ft.test_points(); T = T[T["consensus"].isin(lib.CLS)].reset_index(drop=True)
Zq = np.vstack([d.Zp, d.W(T[EMB].to_numpy(np.float32))])
top = lambda Z, xy: oc.topk(Zq, xyq, Z, xy, k=a2.KMAX)
crop = d.bad["cultivated_test"].to_numpy().astype(bool)
P_GOOD, Q_BAD = [0.02, 0.05, 0.10, 0.25], [None, 0.05, 0.25, 0.50]
BADSETS = {"conv": ({"conv": 1}, "pooled"),
           "conv+adj": ({"conv": 1, "oth_adj10": 1}, "wmean"),
           "conv+adj+niaps.25": ({"conv": 1, "oth_adj10": 1, "niaps_core": .25}, "wmean"),
           "conv+adj+niaps1": ({"conv": 1, "oth_adj10": 1, "niaps_core": 1}, "wmean")}
tgood, tunst, info = {}, {}, {}
for m in ("iav", "iav_detr"):
    cv = d.bad[m].to_numpy()[crop]; g = d.good[m].to_numpy()
    for p in P_GOOD:
        thr = np.nanquantile(cv, p); msk = g <= thr
        tgood[(m, p)] = top(d.Zg[msk], d.xy_g[msk]); info[f"{m} good<=crop q{int(p*100)}"] = (float(thr), float(msk.mean()))
    for q in Q_BAD[1:]:
        thr = np.nanquantile(cv, q); msk = g >= thr
        tunst[(m, q)] = top(d.Zg[msk], d.xy_g[msk]) if msk.sum() >= 25 else None
        info[f"{m} unstable>=crop q{int(q*100)}"] = (float(thr), float(msk.mean()))
for k, v in info.items(): print(f"{k:34s} thr {v[0]:.4f}  share of naturals {v[1]:.3f}")
cands, S = [], []
for m, p, q, (bn, (bw, mode)) in itertools.product(("iav", "iav_detr"), P_GOOD, Q_BAD, BADSETS.items()):
    if q is not None and tunst[(m, q)] is None: continue
    mG = mk_k(25, tgood[(m, p)])
    parts = {b: tb[b] for b in bw}
    w = dict(bw)
    if q is not None: parts["unst"], w["unst"] = tunst[(m, q)], 1.0
    if mode == "pooled" and q is None: s = dor(mG, mk_k(25, *parts.values()))
    elif mode == "pooled": s = dor(mG, mk_k(25, *parts.values()))
    else:
        ds = [dor(mG, mk_k(25, t)) for t in parts.values()]; ws = np.array([w[b] for b in parts])
        s = (np.vstack(ds) * ws[:, None]).sum(0) / ws.sum()
    cands.append({"measure": m, "p_good": p, "q_unst": q, "bad": bn, "share_good": info[f"{m} good<=crop q{int(p*100)}"][1]}); S.append(s)
# named references (quantile rules) from round 2
def ref(metric, qq, uu, bad):
    c = {"name": "x", "metric": metric, "q": qq, "u": uu, "k": 25, "bad": bad, "mode": "pooled", "w": {}}
    return a2.score(c, tg0, tu0, tb, {})
refs = {"F1": ref("all", 1.0, 0.0, ["conv"]), "F2": ref("iav", 0.25, 0.10, ["conv"])}
S = np.array(S); cdf = pd.DataFrame(cands)
train = np.arange(len(cls)) < n
ev_tr, ev_te = Evaluator(cls, efg, train), Evaluator(cls, efg, ~train)
cdf["J_train"] = [ev_tr.J(s) for s in S]; cdf["J_test"] = [ev_te.J(s) for s in S]
for k, s in refs.items(): print(k, "J_train %.3f J_test %.3f" % (ev_tr.J(s), ev_te.J(s)))
pd.set_option("display.width", 250)
cdf.to_parquet(lib.HERE / "results" / "crop_calibrated_candidates.parquet")
print("\nmean over grid  (J_train / J_test)")
for col in ("measure", "p_good", "q_unst", "bad"):
    print(cdf.fillna({"q_unst": -1}).groupby(col)[["J_train", "J_test"]].mean().round(3).to_string(), "\n")
top10 = cdf.sort_values("J_train", ascending=False).head(10); print("top 10 by J_train\n", top10.round(3).to_string())
# nested
fold = d.folds().fold; nest = []
for f in np.unique(fold):
    dist, _ = cKDTree(d.xy_p[fold == f]).query(d.xy_p)
    mtr = np.r_[(fold != f) & (dist > lib.EXCL_M), np.zeros(len(cls) - n, bool)]; mte = np.r_[fold == f, np.zeros(len(cls) - n, bool)]
    e1, e2 = Evaluator(cls, efg, mtr), Evaluator(cls, efg, mte)
    b = int(np.nanargmax([e1.J(s) for s in S])); nest.append((e2.J(S[b]), e2.J(refs["F2"]), e2.J(refs["F1"])))
nest = np.array(nest); print("\nnested held-out J: picked %.3f | F2 %.3f | F1 %.3f" % tuple(nest.mean(0)))
# bootstrap for the best, best with niaps, vs F2
te = np.flatnonzero(~train); order = np.argsort(-cdf.J_train.to_numpy())
bi = int(order[0]); bn_ = next(int(i) for i in order if "niaps" in cdf.bad[i])
out = {}
for nm, i in (("best", bi), ("best with NIAPS", bn_)):
    for base in ("F1", "F2"):
        r = a1.paired_boot(cls[te], efg[te], xyq[te], S[i][te], refs[base][te]); out[f"{nm} - {base}"] = r
        print(nm, cdf.loc[i, ["measure", "p_good", "q_unst", "bad"]].tolist(), "-", base, ": " + "  ".join(f"{g} {x['diff']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}]" for g, x in r.items()))
    tt = ev_te.table(S[i]); print("  test per type (mean of pairs):", {t: round(float(np.nanmean([tt[(t, p)] for p in PAIRS])), 3) for t in TYPES})
(lib.HERE / "results" / "crop_calibrated.json").write_text(json.dumps({"thresholds": info, "bootstrap": out, "nested": nest.mean(0).tolist()}, indent=1, default=float))
