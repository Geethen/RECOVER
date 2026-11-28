"""v8 24: cropland-calibrated stable good pool vs converted + adjacent-bioregion naturals,
with and without core NIAPS points at several weights.

Score = weighted mean of end-member DoRs against the same good pool:
  (w_conv=1, w_adj=1, w_niaps in {0, .1, .25, .5, 1, 2});  good = naturals quieter than the
  2% / 5% percentile of cropland `iav`. Also converted-only (no adjacent) as the reference.
A. thicket: 2,353 training plots + the expert test points, per type, paired cell bootstrap
   against w_niaps = 0 on the test points.
B. every other bioregion: natural vs cropland out of fold (TWCV AUC), with the region's own
   core-NIAPS points (all roles, >= 25 needed) as the NIAPS end-member.
Output: v8/results/niaps_weights.json
"""
import importlib.util
import json
import time

import numpy as np
import pandas as pd

import lib
from lib import EMB


def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


a2 = load("21_autoresearch2.py", "a2")
a1, oc = a2.a1, a2.oc
dor, Evaluator, TYPES, PAIRS = a2.dor, a2.Evaluator, a2.TYPES, a2.PAIRS
WN = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
t0 = time.time()

# ------------------------------------------------------------------ A. thicket
d, n, cls, efg, xyq, tg0, tu0, tb = a2.build()
T = a1.ft.test_points()
T = T[T["consensus"].isin(lib.CLS)].reset_index(drop=True)
Zq = np.vstack([d.Zp, d.W(T[EMB].to_numpy(np.float32))])
crop = d.bad["cultivated_test"].to_numpy().astype(bool)
cv = d.bad["iav"].to_numpy()[crop]
g = d.good["iav"].to_numpy()
mk = oc.mk
train = np.arange(len(cls)) < n
ev_tr, ev_te = Evaluator(cls, efg, train), Evaluator(cls, efg, ~train)
S, rows = {}, []
for p in (0.02, 0.05):
    msk = g <= np.nanquantile(cv, p)
    mG = mk(oc.topk(Zq, xyq, d.Zg[msk], d.xy_g[msk]))
    mC, mA, mN = mk(tb["conv"][:, :25]), mk(tb["oth_adj10"][:, :25]), mk(tb["niaps_core"][:, :25])
    dC, dA, dN = dor(mG, mC), dor(mG, mA), dor(mG, mN)
    S[(p, "conv only")] = dC
    for w in WN:
        S[(p, f"conv+adj+niaps w={w:g}")] = (dC + dA + w * dN) / (2 + w)
    S[(p, "niaps only")] = dN
for (p, nm), s in S.items():
    te = ev_te.table(s)
    rows.append({"cut": f"{int(p * 100)}%", "bad": nm, "J_train": ev_tr.J(s), "J_test": ev_te.J(s),
                 **{f"test_{t[:4]}": float(np.nanmean([te[(t, q)] for q in PAIRS])) for t in TYPES},
                 **{f"test_{q[0][:3]}_{q[1][:3]}": float(np.nanmean([te[(t, q)] for t in TYPES])) for q in PAIRS}})
A = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(A.round(3).to_string(index=False), flush=True)
te_i = np.flatnonzero(~train)
boot = {}
for p in (0.02, 0.05):
    ref = S[(p, "conv+adj+niaps w=0")]
    for w in WN[1:]:
        r = a1.paired_boot(cls[te_i], efg[te_i], xyq[te_i], S[(p, f"conv+adj+niaps w={w:g}")][te_i],
                           ref[te_i], groups=("all",))
        boot[f"{int(p * 100)}% w={w:g} - w=0"] = r["all"]
        print(f"{int(p * 100)}% w_niaps={w:g} minus w=0 (test J): {r['all']['diff']:+.3f} "
              f"[{r['all']['ci'][0]:+.3f},{r['all']['ci'][1]:+.3f}]", flush=True)

# ------------------------------------------------------------------ B. other bioregions
from condition.folds import knndm_folds        # noqa: E402
from condition.whiten import fit_whitener      # noqa: E402
import knndm                                   # noqa: E402

R, D, ids, tf = oc.core_grid()
adj = oc.adjacency(R, ids)
N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
N = N.merge(pd.read_parquet(lib.HERE / "data" / "niaps_national.parquet")[["pid", "niaps_frac3"]], on="pid")
N["core_km"] = oc.core_km(N, R, D, ids, tf)
oth_all = N[N["role"] == "good"].reset_index(drop=True)
rng = np.random.default_rng(lib.SEED)
RULES = ["baseline", "conv only"] + [f"adj w_niaps={w:g}" for w in WN]
out = []
for b, df in N.groupby("bioregion_id"):
    df = df.reset_index(drop=True)
    role = df["role"].to_numpy()
    crp = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    if good.sum() < oc.MIN_LAB or crp.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND or core.sum() < 25:
        continue
    W = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), seed=lib.SEED)
    Z, xy = W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy()
    oth = oth_all[oth_all["bioregion_id"] != b].reset_index(drop=True)
    Zo, xyo = W(oth[EMB].to_numpy(np.float32)), oth[["x", "y"]].to_numpy()
    sel, _ = oc.select_other(int(b), Z[good], oth, Zo, adj, rng)
    ia = sel["D10_adj"]
    if len(ia) < 25:
        continue
    lab = np.flatnonzero(good | crp)
    fr = knndm_folds(xy[lab], xy[aband], seed=lib.SEED)
    tw = knndm.twcv_weights(xy[lab], xy[aband], fr.fold)
    fold = np.full(len(df), -1)
    fold[lab] = fr.fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw.weights
    probe = crp.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= oc.PROBE_CAP else rng.choice(gi, oc.PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crp
    iav = df["iav"].to_numpy(float)
    corei = np.flatnonzero(core)
    for p in (0.02, 0.05):
        Sc = {r: np.full(len(df), np.nan) for r in RULES}
        ok_cut = True
        for f in range(fr.k):
            q = np.flatnonzero(probe & (fold == f))
            if not len(q):
                continue
            G = np.flatnonzero(good & (fold != f))
            Bi = np.flatnonzero((crp & (fold != f)) | built)
            st = G[iav[G] <= np.nanquantile(iav[crp & (fold != f)], p)]
            tk = lambda idx: oc.topk(Z[q], xy[q], Z[idx], xy[idx])    # noqa: E731
            tB = tk(Bi)
            Sc["baseline"][q] = dor(mk(tk(G)), mk(tB))
            if len(st) < 100:
                ok_cut = False
                continue
            mGs = mk(tk(st))
            dC = dor(mGs, mk(tB))
            dA = dor(mGs, mk(oc.topk(Z[q], xy[q], Zo[ia], xyo[ia])))
            dN = dor(mGs, mk(tk(corei)))
            Sc["conv only"][q] = dC
            for w in WN:
                Sc[f"adj w_niaps={w:g}"][q] = (dC + dA + w * dN) / (2 + w)
        if not ok_cut:
            continue
        m = probe & (fold >= 0)
        y = good[m]
        base = oc.wauc(y, Sc["baseline"][m], wt[m])
        for r in RULES:
            a = oc.wauc(y, Sc[r][m], wt[m])
            out.append({"region": str(int(b)), "cut": f"{int(p * 100)}%", "rule": r, "auc": a, "d_base": a - base,
                        "n_core_niaps": int(core.sum())})
    print(f"region {int(b)} done (core NIAPS {int(core.sum())}) ({time.time() - t0:.0f}s)", flush=True)
B = pd.DataFrame(out)
summ = []
for (cut, r), gq in B.groupby(["cut", "rule"]):
    x = gq["d_base"].dropna()
    w0 = B[(B.cut == cut) & (B.rule == "adj w_niaps=0")].set_index("region")["auc"]
    dd = (gq.set_index("region")["auc"] - w0).dropna()
    isadj = r.startswith("adj")
    summ.append({"cut": cut, "rule": r, "n": len(x), "median_auc": gq["auc"].median(),
                 "median_d_base": x.median(), "worse_base": int((x < -5e-4).sum()), "worst_base": x.min(),
                 "median_d_vs_w0": dd.median() if isadj else np.nan,
                 "better_vs_w0": int((dd > 5e-4).sum()) if isadj else np.nan,
                 "worse_vs_w0": int((dd < -5e-4).sum()) if isadj else np.nan})
Bs = pd.DataFrame(summ)
print("\nregions scored:", sorted(B.region.unique(), key=int))
print(Bs.round(3).to_string(index=False))
(lib.HERE / "results" / "niaps_weights.json").write_text(
    json.dumps({"thicket": A.to_dict("records"), "bootstrap": boot, "regions": Bs.to_dict("records")},
               indent=1, default=float))
print(f"done in {time.time() - t0:.0f}s")
