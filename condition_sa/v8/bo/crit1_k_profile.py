"""k profile of the top-10 candidates after the criterion-1 fix (user, 2026-11-16: "top 10 candidates with different k;
k determines the uncertainty interval and the number of indeterminate pixels").
Candidates: runs/nested_crit1/top10_snapped.json (distinct), each at its own k and k = 10, 17, 25, 35, 50; plus the
deployed setting (k 35, shrink .525, cut .05, old 3 km, mean, adj 8.25) at k 5, 17, 35, 50. Per configuration, as
top_defensibility.py: full-data accuracy (M, median invaded / transformed / adjacent AUC), coverage, median half-width
of the old-field DoR interval (bootstrap of all pools, B = 200), and the share of old-field / natural sample points
whose interval clears the bioregion threshold (dec_old = 1 - indeterminate share).
Run: pixi run --as-is python v8/bo/crit1_k_profile.py <shard> <n_shards> -> runs/nested_crit1/k_profile_<shard>.json"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
src = (HERE / "top_defensibility.py").read_text(encoding="utf-8").split("top = json.loads")[0]
exec(compile(src, "top_defensibility_head", "exec"))
OUT = HERE / "runs" / "nested_crit1"
shard, nsh = int(sys.argv[1]), int(sys.argv[2])
top = json.loads((OUT / "top10_snapped.json").read_text())
cands, seen = [], []
for i, s in enumerate(top, 1):
    if s in seen:
        continue
    seen.append(s)
    for k in dict.fromkeys((s["k"], 10, 17, 25, 35, 50)):
        cands.append((f"top{i}_k{k}", {**s, "k": k}))
dep = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25}
cands += [(f"deployed_k{k}", {**dep, "k": k}) for k in (5, 17, 35, 50)]
cands = cands[shard::nsh]
C = nf.Ctx()
res = []
for name, p in cands:
    P = p | {"thr": False, "no_inv_ref": True}
    ev = nf.evaluate(P, C)
    R, pj = ev["regions"], ev["plots"]
    med_ = lambda c: float(np.median([x[c] for x in R if x.get(c) is not None]))  # noqa: E731
    acc = {"M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)])),
           "inv": med_("auc_inv_w"), "tr": med_("auc_tr"), "adj": med_("auc_adj")}
    regs = [g for b in s1.REGIONS if C.R[b].ok for g in [region(C, b, P)] if g is not None]
    tot = sum(int((C.Y[2022].bid == b).sum()) for b in s1.REGIONS if C.R[b].ok)
    med = lambda grp, c: float(np.nanmedian([g[grp][c] for g in regs if grp in g and g[grp][c] is not None]))  # noqa: E731
    sm = acc | {"n_regions": len(regs), "pt_share": sum(g["n_pts"] for g in regs) / tot,
                "min_stable": min(g["n_stable"] for g in regs), "n_adj": sum(g["adj"] for g in regs),
                "half_old": med("old", "half"), "ratio_old": float(np.nanmedian([g["old"]["half"] / g["old"]["iqr"] for g in regs if "old" in g])),
                "dec_old": med("old", "decisive"), "dec_nat": med("nat", "decisive"), "half_nat": med("nat", "half")}
    res.append({"name": name, "params": p, "summary": sm, "regions": regs})
    print(name, {a: (round(v, 3) if isinstance(v, float) else v) for a, v in sm.items()}, flush=True)
    (OUT / f"k_profile_{shard}.json").write_text(json.dumps(res, indent=1, default=float))
