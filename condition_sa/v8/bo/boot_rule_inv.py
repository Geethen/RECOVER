"""Does a bootstrap-equivalence rule favour larger k? (user, 2026-11-11)

Within each outer fold (inner bioregions/plots), and on all data: feasible configurations whose median paired
per-bioregion difference in invaded AUC vs the best configuration has a bootstrap 95% interval reaching 0 are
'equivalent' to the best. Among them pick by (a) largest k, (b) highest plot J, (c) smallest d_mean (= current
rule's tie-break, but with the bootstrap set instead of the 0.005 margin). Writes picks to runs/nested_inv/boot_picks.json;
outer values are computed by boot_rule_eval.py. Run from bo/optenv: pixi run python ../boot_rule_inv.py
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_driver_inv as nd  # noqa: E402

sp = nd.split()
ALL = set(b for g in sp["bioregion_groups"] for b in g)
S = nd.load(nd.OUT / "shared.jsonl")
F = {i: [t for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") == "qlognehvi"] for i in range(5)}
B = 2000


def inv_by_region(t, regs):
    return {r["bioregion"]: r["auc_inv_w"] for r in t["regions"] if r["bioregion"] in regs and r.get("auc_inv_w") is not None
            and np.isfinite(r["auc_inv_w"])}


def full_values(t):
    v, c = nd.part_values(t, ALL, 0, "outer")
    v["J"] = float(np.mean([np.mean([t["plots"][f"Jw_outer_{i}_{y}"] for y in (2022, 2025)]) for i in range(5)]))
    return v, c


def choose(T, vals, regs, seed):
    cand = [(v, t) for t, (v, c) in zip(T, vals) if "error" not in t and nd.ok_cons(c) and nd.meets_floors(v)]
    vb, tb = max(cand, key=lambda x: x[0]["auc_inv"])
    ib = inv_by_region(tb, regs)
    keys = sorted(ib)
    idx = np.random.default_rng(seed).integers(0, len(keys), (B, len(keys)))
    eq = []
    for v, t in cand:
        it = inv_by_region(t, regs)
        d = np.array([it.get(b, np.nan) - ib[b] for b in keys])
        bm = np.nanmedian(d[idx], 1)
        hi = float(np.nanquantile(bm, 0.975))
        if hi >= 0:
            eq.append((v, t))
    ks = sorted(int(round(t["params"]["k"])) for _, t in eq)
    out = {"n_feasible": len(cand), "n_equiv": len(eq), "k_equiv": ks, "best_inv": vb["auc_inv"], "best_k": tb["params"]["k"]}
    dm = lambda v: v["d_mean"] if np.isfinite(v["d_mean"]) else np.inf  # noqa: E731
    out["largest_k"] = nd.snap(max(eq, key=lambda x: (x[1]["params"]["k"], -dm(x[0])))[1]["params"])
    out["best_J"] = nd.snap(max(eq, key=lambda x: x[0]["J"])[1]["params"])
    out["min_d"] = nd.snap(min(eq, key=lambda x: (dm(x[0]), x[1]["params"]["agg_t"]))[1]["params"])
    return out


res = {}
for i in range(5):
    T = S + F[i]
    regs = set(b for j, g in enumerate(sp["bioregion_groups"]) if j != i for b in g)
    res[f"fold{i}"] = choose(T, [nd.inner_of(t, i, sp) for t in T], regs, i)
    print(i, {k: v for k, v in res[f"fold{i}"].items() if k != "k_equiv"}, "k range", res[f"fold{i}"]["k_equiv"][:3], "...", res[f"fold{i}"]["k_equiv"][-3:], flush=True)
T = S + [t for i in range(5) for t in F[i]] + [t for i in range(5) for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") == "snapped"]
res["full"] = choose(T, [full_values(t) for t in T], ALL, 99)
print("full", {k: v for k, v in res["full"].items() if k != "k_equiv"}, flush=True)
print("full k equiv", res["full"]["k_equiv"])
(nd.OUT / "boot_picks.json").write_text(json.dumps(res, indent=1, default=float))
