"""Check nested_eval_v3.py against nested_eval_dec.py (2026-11-21).

Part 1 (must pass): deployed setting (k 35, shrink .525, cut .05, old 3 km, mean, adjacent 8.25 km, invaded never
references) with geo_s = 1 (pure embedding), p = 1 (= agg_t 1) and min_sizes "old" (25 / 25 / 20): every 2022
plot key and every region key of nested_eval_dec (30 bioregions: REGIONS without 76) bit-identical, None
pattern included; new keys (reportable, n_ref_deployed) extra.
Part 2 (information): the same setting with the new minimum sizes (35), and geo_s = 0 / 0.5 / 0.8: medians and
timings; also checks the exact and approximate bootstrap paths agree near n = 2000.
Run: pixi run --as-is python v8/bo/test_nested_v3.py
"""
import sys
import time

import numpy as np

import nested_eval_dec as nd
import nested_eval_fast as nf
import nested_eval_v3 as n3

DEP = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "adj_km": 8.25, "thr": False, "no_inv_ref": True}


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def summary(r):
    R = r["regions"]
    med = lambda c: float(np.median([x[c] for x in R if x.get(c) is not None]))  # noqa: E731
    J = float(np.mean([r["plots"][f"Jw_outer_{i}_2022"] for i in range(5)]))
    nat = min(x["nat_scored"] for x in R if x["reportable"])
    return (f"J {J:.4f} tr {med('auc_tr'):.4f} inv {med('auc_inv_w'):.4f} adj {med('auc_adj'):.4f} dec {med('dec'):.4f} "
            f"half {med('half_med'):.4f} nat_min(reportable) {nat:.3f} n_reportable {sum(x['reportable'] for x in R)}/{len(R)}")


def main():
    t0 = time.time()
    C2 = nf.Ctx()
    C3 = n3.Ctx()
    print(f"contexts {time.time() - t0:.0f} s", flush=True)
    t1 = time.time()
    a = nd.evaluate(DEP | {"agg_t": 1.0}, C2, regions=n3.REGIONS)
    t2 = time.time()
    b = n3.evaluate(DEP | {"p": 1.0, "geo_s": 1.0, "min_sizes": "old"}, C3)
    t3 = time.time()
    bad = [k for k in a["plots"] if k.endswith("_2022") and not same(a["plots"][k], b["plots"].get(k, "missing"))]
    bad += [k for k in b["plots"] if k not in a["plots"]]
    if [r["bioregion"] for r in a["regions"]] != [r["bioregion"] for r in b["regions"]]:
        bad.append("region list")
    for ra, rb in zip(a["regions"], b["regions"]):
        ra = {k: v for k, v in ra.items() if k != "thr_shift"}        # threshold-shift check: off (thr False), not in v3
        if set(rb) - set(ra) != {"reportable", "n_ref_deployed"} or set(ra) - set(rb):
            bad.append(f"keys {ra['bioregion']}")
        bad += [f"{ra['bioregion']}:{k}" for k in ra if not same(ra[k], rb.get(k))]
    ok = not bad
    print(f"{'PASS' if ok else 'FAIL ' + str(bad[:12])} part 1: dec {t2 - t1:.0f} s, v3 {t3 - t2:.0f} s | {summary(b)}", flush=True)
    print("not reportable:", [(x["bioregion"], x["n_ref_deployed"]) for x in b["regions"] if not x["reportable"]], flush=True)
    for name, extra in (("new sizes", {"p": 1.0, "geo_s": 1.0}), ("geo_s 0.8", {"p": 1.0, "geo_s": 0.8}),
                        ("geo_s 0.5", {"p": 1.0, "geo_s": 0.5}), ("geo_s 0", {"p": 1.0, "geo_s": 0.0}),
                        ("p -10", {"p": -10.0, "geo_s": 1.0})):
        t = time.time()
        r = n3.evaluate(DEP | extra, C3)
        print(f"{name}: {time.time() - t:.0f} s | {summary(r)}", flush=True)
    # exact vs approximate bootstrap near the switch (one bioregion, one fold pool)
    R = C3.R[20]
    Z = n3.wrows(R.Xu, n3.whitener(R.stats[0], 0.525))
    st = np.flatnonzero(R.good & (R.fold != 0))
    p = n3.Pool(Z[st], R.xy[st])
    q = np.flatnonzero(R.nat_probe & (R.fold == 0))[:60]
    for n in (n3.N_EXACT,):
        e0, eb = n3.boot_means(p, Z[q], R.xy[q], 35, 3000.0, n, np.random.default_rng(1))
        n3.N_EXACT, keep = -1, n3.N_EXACT
        a0, ab = n3.boot_means(p, Z[q], R.xy[q], 35, 3000.0, n, np.random.default_rng(1))
        n3.N_EXACT = keep
        g = n3.geo_knn(p, Z[q], R.xy[q], 35, 3000.0, n)
        print(f"n {n}: point exact-vs-geo_knn max {np.nanmax(np.abs(e0 - g)):.2e}, approx-vs-geo_knn {np.nanmax(np.abs(a0 - g)):.2e}; "
              f"draw SD exact {np.nanmedian(np.nanstd(eb, 0)):.5f} approx {np.nanmedian(np.nanstd(ab, 0)):.5f}", flush=True)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
