"""Check that nested_eval_dec.py reproduces nested_eval_fast.py exactly (2026-11-21).

Configurations: the deployed setting (deploy.py "nested_inv": k 35, shrink 0.525, cut 0.05, old 3 km, mean,
adjacent 8.25 km, invaded never references) and the pre-optimisation setting (stage1_eval.DEPLOYED), all 31
bioregions. Pass: every key nested_eval_fast returns (plots and region rows) is bit-identical in
nested_eval_dec (None pattern included); the new keys (dec, dec_nat, dec_old, half_med, thr_dec, n_dec) are
extra. Also prints the four objectives (all-bioregion medians) and the median decisive share, and the timing.
Run: pixi run python v8/bo/test_nested_dec.py
"""
import sys
import time

import numpy as np

import nested_eval_dec as nd
import nested_eval_fast as nf

CONFIGS = {"deployed_k35": {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25},
           "pre_opt": {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "agg_t": 0.0, "adj_km": 10.0}}
NEW = {"dec", "dec_nat", "dec_old", "half_med", "thr_dec", "n_dec"}


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def main():
    C = nf.Ctx()
    ok = True
    for name, P in CONFIGS.items():
        P = P | {"thr": False, "no_inv_ref": True}
        t0 = time.time()
        a = nf.evaluate(P, C)
        t1 = time.time()
        b = nd.evaluate(P, C)
        t2 = time.time()
        bad = [k for k in a["plots"] if not same(a["plots"][k], b["plots"][k])]
        if [r["bioregion"] for r in a["regions"]] != [r["bioregion"] for r in b["regions"]]:
            bad.append("region list")
        for ra, rb in zip(a["regions"], b["regions"]):
            if set(rb) - set(ra) != NEW:
                bad.append(f"keys {ra['bioregion']}")
            bad += [f"{ra['bioregion']}:{k}" for k in ra if not same(ra[k], rb[k])]
        ok &= not bad
        med = lambda c: float(np.median([r[c] for r in b["regions"] if r.get(c) is not None]))  # noqa: E731
        J = float(np.mean([b["plots"][f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)]))
        print(f"{'PASS' if not bad else 'FAIL ' + str(bad[:10])} {name}: fast {t1 - t0:.1f} s, dec {t2 - t1:.1f} s | "
              f"J {J:.4f} tr {med('auc_tr'):.4f} inv {med('auc_inv_w'):.4f} adj {med('auc_adj'):.4f} | "
              f"dec {med('dec'):.4f} nat {med('dec_nat'):.4f} old {med('dec_old'):.4f} half {med('half_med'):.4f} "
              f"n_bio {sum(r.get('dec') is not None for r in b['regions'])}", flush=True)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
