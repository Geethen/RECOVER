"""One-at-a-time profiles of the two contested rules around the deployed bioregion settings (user, 2026-11-10):
the old-field buffer (reference points must lie more than old_km from every old field) and the stability cut
(reference points' year-to-year variability <= this quantile of the bioregion's cropland variability;
cut 1.0 = practically no stability rule). Everything else = deployed (k 17, shrink .075, mean, adjacent 1.25 km).
Out-of-fold values exactly as nested_eval_fast.evaluate (k-NNDM folds, TWCV weights); no selection is made, so
the values are descriptive CV estimates of fixed settings. M (plot J) = mean over the five outer plot parts
(every plot once) and both years; AUCs = medians over the 31 bioregions; paired differences vs deployed per
bioregion. Output: runs/profile_old_cut.json
Run: pixi run --as-is python v8/bo/profile_old_cut.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402

DEP = {"k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25, "thr": False}
OLD = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
CUT = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]


def summary(res):
    R = res["regions"]
    med = lambda c: float(np.median([r[c] for r in R if r.get(c) is not None]))  # noqa: E731
    pj = res["plots"]
    J = float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)]))
    return {"M": J, "auc_tr": med("auc_tr"), "auc_inv": med("auc_inv_w"), "auc_adj": med("auc_adj"),
            "d_good_km": med("d_good_km"), "d_bad_km": med("d_bad_km"),
            "n_stable_min": int(min(r["n_stable_min"] for r in R)), "nat_scored_min": min(r["nat_scored"] for r in R),
            "n_bioregions": len(R), "n_stable20_2022": pj["n_stable20_2022"]}


def main():
    C = nf.Ctx()
    out = {"deployed": DEP, "old_km": {}, "cut": {}}
    base = nf.evaluate(DEP, C)
    bmap = {r["bioregion"]: r for r in base["regions"]}
    for name, vals in (("old_km", OLD), ("cut", CUT)):
        for v in vals:
            res = base if v == DEP[name] else nf.evaluate({**DEP, name: v}, C)
            s = summary(res)
            for c, key in (("auc_tr", "auc_tr"), ("auc_inv_w", "auc_inv")):
                d = [r[c] - bmap[r["bioregion"]][c] for r in res["regions"]
                     if r.get(c) is not None and bmap.get(r["bioregion"], {}).get(c) is not None]
                s[f"paired_{key}_median"] = float(np.median(d)) if d else None
                s[f"paired_{key}_share_pos"] = float(np.mean(np.array(d) > 0)) if d else None
            out[name][str(v)] = s
            print(name, v, {k: round(x, 3) if isinstance(x, float) else x for k, x in s.items()}, flush=True)
    (HERE / "runs" / "profile_old_cut.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
