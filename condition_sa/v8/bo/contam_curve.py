"""Exclusion-radius curve of the national hybrid score (user, 2026-11-09). One-off diagnostic, not a BO objective.

For the deployed bioregion parameters and the stage-1 pick (local settings deployed: k_local 25, pad 1), score per
reported bioregion with the stage-2 code (stage2_eval.build / score_points) at exclusion radii 0 (no exclusion,
self-matches allowed), 0.5, 1, 2, 3, 5, 10, 20 km:
  old    up to 300 old-field (unlabelled) points - never in a reference pool, so no self-match is possible
  stable up to 300 stable reference-pool members - in the good pool, so they can match themselves (the
         threshold-fitting set of 41_ / stage 2)
  conv   up to 300 converted pool members (cropland + built-up) - in the converted pool
For each set and radius: mean hybrid DoR (local where a local ring exists, else bioregion), mean bioregion DoR,
local share, median ring radius, share of points whose ring radius differs from the 3 km one; the change of each
mean from the 3 km value. Writes v8/bo/contam_curve.json.
Run: pixi run python v8/bo/contam_curve.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage2_eval as s2  # noqa: E402
from stage2_eval import EMB, deploy, lib, s1  # noqa: E402

RADII = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)
N_PTS, K_LOC, PAD = 300, 25, 1.0


def run(P, N, regions):
    acc = {s: {r: {"hyb": [], "bio": [], "local": [], "r_km": [], "r_diff": []} for r in RADII}
           for s in ("old", "stable", "conv")}
    for b in regions:
        m = s2.build(N, b, P)
        if m is None:
            continue
        df, role = m["df"], m["df"]["role"].to_numpy()
        rng = np.random.default_rng([lib.SEED, b, 1109])
        sets = {"old": np.flatnonzero(role == "unlabelled"), "stable": np.flatnonzero(m["stable"]),
                "conv": np.flatnonzero(role == "bad")}
        for s, idx in sets.items():
            if not len(idx):
                continue
            idx = idx if len(idx) <= N_PTS else np.sort(rng.choice(idx, N_PTS, replace=False))
            X, xy = df[EMB].to_numpy(np.float32)[idx], df[["x", "y"]].to_numpy()[idx]
            res = {r: s2.score_points(m, X, xy, P, r * 1000.0, K_LOC, PAD) for r in RADII}
            r3 = res[3.0]["r_km"]
            for r, o in res.items():
                loc = o["local"] & np.isfinite(o["loc"])
                a = acc[s][r]
                a["hyb"].append(np.where(loc, o["loc"], o["bio"]))
                a["bio"].append(o["bio"])
                a["local"].append(loc)
                a["r_km"].append(np.where(loc, o["r_km"], np.nan))
                a["r_diff"].append(~((o["r_km"] == r3) | (np.isnan(o["r_km"]) & np.isnan(r3))))
        print(f"  bioregion {b} done", flush=True)
    out = {}
    for s, by_r in acc.items():
        rows = {}
        for r, a in by_r.items():
            c = {k: np.concatenate(v) for k, v in a.items()}
            rows[r] = {"n": int(len(c["hyb"])), "hyb_mean": float(np.nanmean(c["hyb"])),
                       "bio_mean": float(np.nanmean(c["bio"])), "local_share": float(c["local"].mean()),
                       "ring_median_km": float(np.nanmedian(c["r_km"])) if np.isfinite(c["r_km"]).any() else None,
                       "ring_changed_vs_3km": float(c["r_diff"].mean()),
                       "hyb": c["hyb"]}
        h3 = rows[3.0]["hyb"]
        for r, v in rows.items():
            d = v.pop("hyb") - h3
            v["hyb_minus_3km_mean"] = float(np.nanmean(d))
            v["hyb_minus_3km_p90_abs"] = float(np.nanpercentile(np.abs(d), 90))
            v["bio_minus_3km_mean"] = v["bio_mean"] - rows[3.0]["bio_mean"] if r != 3.0 else 0.0
        out[s] = {str(r): v for r, v in rows.items()}
    return out


def main():
    t0 = time.time()
    N = deploy.national(2022)
    regions = sorted(int(b) for b in s1.REGIONS)
    pick = json.loads((HERE / "runs" / "stage1" / "pick_params.json").read_text())
    res = {"radii_km": RADII, "k_local": K_LOC, "pad": PAD, "n_per_set_per_bioregion": N_PTS, "configs": {}}
    for name, P in (("deployed", dict(s1.DEPLOYED)), ("stage1_pick", {**s1.DEPLOYED, **pick})):
        print(name, flush=True)
        res["configs"][name] = {"params": P, "sets": run(P, N, regions)}
    res["seconds"] = round(time.time() - t0, 1)
    (HERE / "contam_curve.json").write_text(json.dumps(res, indent=1))
    for name, c in res["configs"].items():
        print(f"\n{name}")
        for s, rows in c["sets"].items():
            print(f"  {s:6s} " + "  ".join(f"{r}km {v['hyb_minus_3km_mean']:+.4f}/{v['local_share']:.2f}"
                                           for r, v in rows.items()))


if __name__ == "__main__":
    main()
