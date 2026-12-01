"""Base evaluator of the nested search: scores one candidate setting on all bioregions and on the field plots.

First layer of the evaluator chain (evaluator_base -> evaluator_fast -> evaluator_decisive -> evaluator). It is the
slow reference implementation; the later layers return the same numbers faster or add objectives.
One call = one setting. It computes everything for ALL bioregions and plot folds; the search (nested_search.py)
reads only the inner part while it optimises an outer fold and reads the outer part only after that fold's
setting is chosen.

Per bioregion (stage1_bioregion.region, out-of-fold knndm folds + TWCV weights): auc_tr, auc_inv, auc_adj,
nat_scored; plus
  thr_shift  bioregion-scope Youden threshold (stable references vs converted points, <= 600 each, full-data
             model) scored with the 3 km exclusion minus the same scored with 5 km. Thresholds are fitted on pool
             members, the only points that can match themselves, so this is the contamination that reaches the
             classes (the exclusion itself is fixed at 3 km).
Plots: J on each outer plot-fold pair and on the other 8 folds (the search averages 2022 and 2025).
This file also defines the fixed split used by the search: 5 outer folds of bioregions (dealt round-robin within
biome, bioregions with invaded test points first) and the 10 knndm plot folds in 5 pairs. The split is drawn once,
before any result of the search is read, and stored in nested_split.json.
Inputs: results/ecology_bioregions.csv, results/tuning/stage1/trials.jsonl (to see which bioregions have invaded
points), the national and plot tables read by stage1_bioregion / stage2_local.
Outputs: a JSON result on stdout ("RESULT {...}"); nested_split.json (first call only).
Run: pixi run python workflow/tuning/evaluator_base.py '{"k": 15}'
Imported by evaluator_fast.py.
"""
import paths
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_bioregion as s1  # noqa: E402
import stage2_local as s2  # noqa: E402
from stage1_bioregion import EMB, shared, knn_mean, combine, dor, unit_rows  # noqa: E402

NSPLIT = HERE / "nested_split.json"
N_THR, FAR_KM = 600, 5.0


def nested_split():
    """5 outer folds: bioregions dealt round-robin within biome (bioregions with a NIAPS test spread first),
    and the 10 knndm plot folds in 5 pairs. Fixed once."""
    if NSPLIT.exists():
        return json.loads(NSPLIT.read_text())
    eco = pd.read_csv(paths.RESULTS / "ecology_bioregions.csv")[["bioregion_id", "biome"]]
    eco = eco[eco.bioregion_id.isin(s1.REGIONS)]
    t0 = json.loads((paths.TUNING / "stage1" / "trials.jsonl").read_text().splitlines()[0])
    has_inv = {r["bioregion"] for r in t0["regions"] if r.get("auc_inv") is not None}
    rng = np.random.default_rng([shared.SEED, 1109])
    eco["inv"] = eco.bioregion_id.isin(has_inv)
    eco["u"] = rng.random(len(eco))
    eco = eco.sort_values(["biome", "inv", "u"], ascending=[True, False, True])
    groups = [[] for _ in range(5)]
    for i, b in enumerate(eco.bioregion_id):
        groups[i % 5].append(int(b))
    sp = s1.split()
    folds = sorted(set(sp["plot_fold"]))
    perm = [int(x) for x in rng.permutation(folds)]
    pairs = [sorted(perm[2 * i:2 * i + 2]) for i in range(5)]
    out = {"bioregion_groups": groups, "plot_pairs": pairs, "has_inv": sorted(has_inv),
           "note": "fixed 2026-11-09 before any nested result was read"}
    NSPLIT.write_text(json.dumps(out, indent=1))
    return out


def thr_shift(N, b, P):
    m = s2.build(N, b, P)
    if m is None:
        return None
    df = m["df"]
    role = df["role"].to_numpy()
    rs = np.random.default_rng([shared.SEED, b, 7])
    si, ci = np.flatnonzero(m["stable"]), np.flatnonzero(role == "bad")
    si = si if len(si) <= N_THR else np.sort(rs.choice(si, N_THR, replace=False))
    ci = ci if len(ci) <= N_THR else np.sort(rs.choice(ci, N_THR, replace=False))
    q = np.r_[si, ci]
    Zq = np.ascontiguousarray(m["W"](df[EMB].to_numpy(np.float32)[q]), np.float32)
    xy = df[["x", "y"]].to_numpy()[q]
    y = np.r_[np.ones(len(si), bool), np.zeros(len(ci), bool)]
    k = int(P["k"])
    thr = []
    for excl in (3000.0, FAR_KM * 1000.0):
        mG = knn_mean(Zq, xy, *m["pools"]["good"], k, excl)
        T = [dor(mG, knn_mean(Zq, xy, *m["pools"][t], k, excl)) for t in ("conv", "adj", "niaps") if t in m["pools"]]
        thr.append(s2.youden(combine(T, P["agg_t"]), y))
    return thr[0] - thr[1]


def evaluate(P):
    t0 = time.time()
    P = {**s1.DEPLOYED, **P, "excl_km": 3.0}
    ns = nested_split()
    pj, Ns = s1.plots_J(P, s1.split(), pairs=ns["plot_pairs"])
    N = Ns[2022]
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    oth_u = unit_rows(oth_all[EMB].to_numpy(np.float32))
    rows = []
    for b in s1.REGIONS:
        r = s1.region(b, N[N["bioregion_id"] == b].reset_index(drop=True), oth_all, oth_u, N.attrs["adj"], P)
        if r:
            r["thr_shift"] = thr_shift(N, b, P)
            rows.append(r)
    R = pd.DataFrame(rows)
    return {"params": P, "plots": pj, "regions": R.replace({np.nan: None}).to_dict("records"),
            "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "{}"
    res = evaluate(json.loads(arg))
    print("RESULT " + json.dumps(res, default=float))
