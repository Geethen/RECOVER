"""Check nested_eval_fast.py against the reference nested_eval.py (2026-11-09).

Default: a subset of 6 bioregions (20 and five others, with and without a NIAPS term) and 4 configurations
(deployed, configuration A, a soft-min / small-k point, a large-k / no-old-field-rule point), all plot J values.
--full: all 31 bioregions for configuration A (about 2 min for the reference).
Pass: identical structure (keys, bioregions, None/NaN pattern, counts) and every number within TOL = 1e-4.
Not bit-identical by design: OpenBLAS sgemm rounds ~0.1-0.4% of rows differently in the last float32 bit when
whitening a row subset (the adjacent pool), which can swap one tied-close AUC pair (seen: 1.2e-5 on one plot J).
Run: pixi run python v8/bo/test_nested_fast.py [--full]
"""
import sys
import time

import numpy as np
import pandas as pd

import nested_eval as ne
import nested_eval_fast as nf
import stage1_eval as s1
from stage1_eval import EMB, unit_rows

CONFIGS = [{},
           {"k": 15, "shrink": 0.05, "cut": 0.05, "old_km": 3.75, "agg_t": 0.0, "adj_km": 30.0},
           {"k": 6, "shrink": 0.5, "cut": 0.008, "old_km": 1.3, "agg_t": 0.45, "adj_km": 3.0},
           {"k": 90, "shrink": 0.012, "cut": 0.03, "old_km": 0.0, "agg_t": 1.0, "adj_km": 0.0}]
SUBSET = [20, 1, 39, 68, 74, 86]
TOL = 1e-4


def reference(P, regions):
    """nested_eval.evaluate restricted to `regions` (same code path)."""
    t0 = time.time()
    P = {**s1.DEPLOYED, **P, "excl_km": 3.0}
    ns = ne.nested_split()
    pj, Ns = s1.plots_J(P, s1.split(), pairs=ns["plot_pairs"])
    N = Ns[2022]
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    oth_u = unit_rows(oth_all[EMB].to_numpy(np.float32))
    rows = []
    for b in regions:
        r = s1.region(b, N[N["bioregion_id"] == b].reset_index(drop=True), oth_all, oth_u, N.attrs["adj"], P)
        if r:
            r["thr_shift"] = ne.thr_shift(N, b, P)
            rows.append(r)
    return {"plots": pj, "regions": pd.DataFrame(rows).replace({np.nan: None}).to_dict("records"),
            "seconds": round(time.time() - t0, 1)}


def _num(x):
    return None if x is None else float(x)


def _close(x, y):
    """(equal, |diff|): None, NaN and +-inf must match exactly; finite values give their difference."""
    x, y = _num(x), _num(y)
    if x is None or y is None:
        return (x is None) == (y is None), 0.0
    if not (np.isfinite(x) and np.isfinite(y)):
        return (np.isnan(x) and np.isnan(y)) or x == y, 0.0
    return True, abs(x - y)


def diff(a, b):
    """Largest absolute difference over plot values and region rows; inf on any structural mismatch
    (key sets, bioregion list, None/NaN/inf pattern, integer counts)."""
    if not set(a["plots"]) <= set(b["plots"]):          # the fast evaluator may add keys (weighted J)
        return np.inf, "plot keys"
    worst, where = 0.0, ""
    for k in a["plots"]:
        ok, d = _close(a["plots"][k], b["plots"][k])
        if not ok:
            return np.inf, f"plots {k} non-finite pattern"
        if d > worst:
            worst, where = d, f"plots {k}"
    if [r["bioregion"] for r in a["regions"]] != [r["bioregion"] for r in b["regions"]]:
        return np.inf, "region list"
    for ra, rb in zip(a["regions"], b["regions"]):
        if not set(ra) <= set(rb):                      # ... and weighted invaded AUC
            return np.inf, f"keys {ra['bioregion']}"
        for k in ra:
            if k.startswith("n_") and ra[k] != rb[k]:
                return np.inf, f"count {ra['bioregion']} {k}"
            ok, d = _close(ra[k], rb[k])
            if not ok:
                return np.inf, f"region {ra['bioregion']} {k} None/non-finite pattern"
            if d > worst:
                worst, where = d, f"region {ra['bioregion']} {k}"
    return worst, where


def main():
    full = "--full" in sys.argv
    regions = s1.REGIONS if full else SUBSET
    configs = CONFIGS[1:2] if full else CONFIGS
    t0 = time.time()
    C = nf.Ctx()
    print(f"fast context {time.time() - t0:.1f} s", flush=True)
    ok = True
    for P in configs:
        ref = reference(P, regions)
        t1 = time.time()
        fast = nf.evaluate(P, C, regions=regions)
        tf = time.time() - t1
        d, where = diff(ref, fast)
        ok &= d <= TOL
        print(f"{'PASS' if d <= TOL else 'FAIL'} {P or 'deployed'}: max |diff| {d:.2e} ({where}); "
              f"reference {ref['seconds']} s, fast {tf:.1f} s", flush=True)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
