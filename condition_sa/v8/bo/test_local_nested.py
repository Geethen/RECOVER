"""Checks of local_nested_eval.py (2026-11-10).
1. "bio" configuration = nested_eval_fast.region (auc_tr, auc_inv_w, nat_scored) and plots_J (Jw parts): exact.
2. Ring radius and local k-NN means = a slow reference written the 41_v8_local.py way (counts in (INNER, R] per
   STEP, pool = references within R of the cell centre via query_ball_point, stage1_eval.knn_mean with the 3 km
   exclusion) on probes of one fold, k_local 10 / 25 / 50. Tolerance 1e-6 (same float32 summation order).
Run: pixi run --as-is python v8/bo/test_local_nested.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import local_nested_eval as le  # noqa: E402
import nested_eval_fast as nf  # noqa: E402
import stage1_eval as s1  # noqa: E402
from stage1_eval import lib  # noqa: E402

P = {**s1.DEPLOYED, "k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25, "excl_km": 3.0}
REGS = [20, 15, 73]
C = nf.Ctx()
bad = 0

# 1. bioregion configuration
for b in REGS:
    ref = nf.region(C, C.R[b], P)
    new = le.region_local(C, C.R[b], P)["configs"]["bio"]
    for c_ref, c_new in (("auc_tr", "auc_tr"), ("auc_inv_w", "auc_inv_w"), ("nat_scored", "nat_scored")):
        a, n = ref[c_ref], new[c_new]
        same = (a is None or not np.isfinite(a)) and not np.isfinite(n) if (a is None or not np.isfinite(n)) else a == n
        print(f"bio {b} {c_ref}: ref {a} new {n} {'OK' if same else 'DIFF'}")
        bad += not same
pj_ref = nf.plots_J(C, P, C.ns["plot_pairs"])
pj_new = le.plots_local(C, P, C.ns["plot_pairs"])["bio"]
for key in [f"Jw_{p}_{y}" for p in ("inner_0", "outer_0", "inner_3") for y in (2022, 2025)]:
    same = pj_ref[key] == pj_new[key]
    print(f"plots {key}: ref {pj_ref[key]:.6f} new {pj_new[key]:.6f} {'OK' if same else 'DIFF'}")
    bad += not same

# 2. local rings and means against a slow reference (bioregion 20, fold 0)
R = C.R[20]
Y = C.Y[2022]
f = 0
w = nf.whitener(R.stats[f], P["shrink"])
Z = nf.wrows(R.Xu, w)
far = s1.far_rule(R.d_old, P["old_km"])
G = np.flatnonzero(R.good & (R.fold != f))
st = G[(R.iav[G] <= np.nanquantile(R.iav[R.crop & (R.fold != f)], P["cut"])) & far[G]]
Bi = np.flatnonzero((R.crop | R.built) & (R.fold != f))
pG, pB = nf.Pool(Z[st], R.xy[st]), nf.Pool(Z[Bi], R.xy[Bi])
q = np.flatnonzero((R.nat_probe | R.crop) & (R.fold == f))
q = np.sort(np.random.default_rng(5).choice(q, min(150, len(q)), replace=False))
Zq, xq = Z[q], R.xy[q]
cen = le.cell_centre(xq)
ks = np.asarray([10, 25, 50], np.int64)
r_new = le.ring_radius(cen, pG.tr, pB.tr, ks)
g_new, _ = le.ring_means(Zq, xq, cen, pG, np.where(np.isfinite(r_new), r_new * 1e3, np.nan), ks)
c_new, _ = le.ring_means(Zq, xq, cen, pB, np.where(np.isfinite(r_new), r_new * 1e3, np.nan), ks)
xyG, xyB = R.xy[st], R.xy[Bi]
mx_r, mx_m = 0, 0.0
for i in range(len(q)):
    for j, kl in enumerate(ks):
        r_ref = np.nan
        for Rs in le.STEPS:
            ng = pG.tr.query_ball_point(cen[i], Rs * 1e3, return_length=True) - pG.tr.query_ball_point(cen[i], le.INNER, return_length=True)
            nb = pB.tr.query_ball_point(cen[i], Rs * 1e3, return_length=True) - pB.tr.query_ball_point(cen[i], le.INNER, return_length=True)
            if ng >= kl and nb >= kl:
                r_ref = Rs
                break
        if not (r_ref == r_new[i, j] or (np.isnan(r_ref) and np.isnan(r_new[i, j]))):
            mx_r += 1
            continue
        if np.isnan(r_ref):
            continue
        ig = np.array(pG.tr.query_ball_point(cen[i], r_ref * 1e3), np.int64)
        ic = np.array(pB.tr.query_ball_point(cen[i], r_ref * 1e3), np.int64)
        gm = s1.knn_mean(Zq[i:i + 1], xq[i:i + 1], Z[st][ig], xyG[ig], int(kl), 3000.0)[0]
        cm = s1.knn_mean(Zq[i:i + 1], xq[i:i + 1], Z[Bi][ic], xyB[ic], int(kl), 3000.0)[0]
        mx_m = max(mx_m, abs(gm - g_new[i, j]), abs(cm - c_new[i, j]))
print(f"rings: {mx_r} radius mismatches of {len(q) * len(ks)}; max |local mean diff| {mx_m:.2e}")
bad += mx_r > 0 or mx_m > 1e-6
print("ALL OK" if not bad else f"{bad} FAILURES")
