"""Follow-up checks from the Fable review (2026-11-10).

1. Invaded points in the reference pool: the stable pool does not exclude core invaded points (they also form
   the invaded contrast pool). Rerun the buffer profile (0, 3, 4 km) with the reference pool cleared of
   (a) core invaded points (niaps_frac3 == 1) and (b) any mapped invasion (niaps_frac3 > 0). If invaded AUC at
   0-3 km then reaches the 4 km level, the buffer's gain is mainly the removal of invaded points.
   Same out-of-fold scores as nested_eval_fast.region (M with the full-data bioregion-20 model, same filter).
2. Geographic neighbours with relaxed pool rules (old_km 0, cut 1.0; and old_km 3): geo_eval variants, so that
   ground-nearest references can be near.
Output: runs/check_followups.json. Run: pixi run --as-is python v8/bo/check_followups.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
import stage1_eval as s1  # noqa: E402
import geo_eval as ge  # noqa: E402
from stage1_eval import deploy  # noqa: E402

DEP = {"k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25, "thr": False}


def summary(res, base=None):
    R = res["regions"]
    med = lambda c: float(np.median([r[c] for r in R if r.get(c) is not None]))  # noqa: E731
    pj = res["plots"]
    s = {"M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)])),
         "auc_tr": med("auc_tr"), "auc_inv": med("auc_inv_w"), "n_stable_min": int(min(r["n_stable_min"] for r in R))}
    if base:
        bm = {r["bioregion"]: r for r in base["regions"]}
        for c, key in (("auc_tr", "tr"), ("auc_inv_w", "inv")):
            d = np.array([r[c] - bm[r["bioregion"]][c] for r in R if r.get(c) is not None and bm[r["bioregion"]].get(c) is not None])
            s[f"paired_{key}_vs_base"] = float(np.median(d))
            s[f"paired_{key}_share_pos"] = float(np.mean(d > 0))
    return s


def main():
    C = nf.Ctx()
    frac = {y: deploy.national(y)["niaps_frac3"].to_numpy() for y in (2022, 2025)}
    out = {"invaded_in_reference": {}, "geo_relaxed": {}}
    base = nf.evaluate(DEP, C)
    keep = {y: C.Y[y].d_old.copy() for y in (2022, 2025)}
    keepR = {b: C.R[b].d_old.copy() for b in C.R if C.R[b].ok}
    for filt, thr in (("none", None), ("core", 1 - 1e-6), ("any", 1e-9)):
        # invaded points are marked as lying on an old field (d_old = -1), so the far-from-old-field rule drops
        # them from the reference pool; old_km 1e-6 then means "no buffer" (no untransformed point lies at 0 m)
        for y in (2022, 2025):
            C.Y[y].d_old = keep[y].copy()
            if thr is not None:
                C.Y[y].d_old[frac[y] >= thr] = -1.0
        for b0 in keepR:
            C.R[b0].d_old = C.Y[2022].d_old[C.R[b0].rows]
        for o in (0.0, 3.0, 4.0):
            oo = 1e-6 if (thr is not None and o == 0.0) else o
            res = nf.evaluate({**DEP, "old_km": oo}, C)
            out["invaded_in_reference"][f"{filt}_{o}"] = summary(res, base)
            print(filt, o, {k: round(v, 3) for k, v in out["invaded_in_reference"][f"{filt}_{o}"].items()}, flush=True)
    for y in (2022, 2025):
        C.Y[y].d_old = keep[y]
    for b0 in keepR:
        C.R[b0].d_old = keepR[b0]
    for name, over in (("old0_cutall", {"old_km": 0.0, "cut": 1.0}), ("old3", {"old_km": 3.0})):
        ge.P = {**ge.P, **over}
        rows = [ge.region_geo(C, C.R[b]) for b in s1.REGIONS if C.R[b].ok]
        M = ge.plots_geo(C)
        summ = {}
        for v in ("emb", "geo17", "geo25", "geo100emb", "geo250emb"):
            tr = [r["variants"][v]["auc_tr"] for r in rows if r["variants"][v]["auc_tr"] is not None]
            inv = [r["variants"][v]["auc_inv_w"] for r in rows if r["use_inv"] and r["variants"][v]["auc_inv_w"] is not None
                   and np.isfinite(r["variants"][v]["auc_inv_w"])]
            dtr = [r["variants"][v]["auc_tr"] - r["variants"]["emb"]["auc_tr"] for r in rows
                   if r["variants"][v]["auc_tr"] is not None and r["variants"]["emb"]["auc_tr"] is not None]
            summ[v] = {"M": M[v], "auc_tr": float(np.median(tr)), "auc_inv": float(np.median(inv)),
                       "paired_tr": float(np.median(dtr)), "paired_tr_share_pos": float(np.mean(np.array(dtr) > 0)),
                       "geo17_km": float(np.nanmedian([r["geo17_median_km_good"] or np.nan for r in rows]))}
            print(name, v, {k: round(x, 3) for k, x in summ[v].items()}, flush=True)
        out["geo_relaxed"][name] = summ
        ge.P = {**ge.P, "old_km": 4.0, "cut": 0.05}
    (HERE / "runs" / "check_followups.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
