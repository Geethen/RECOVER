"""v8 experiment 9b: natural points of OTHER bioregions as a bad end, on the thicket plots.

Idea: within Albany Thicket, degraded thicket opens up and may look like the
neighbouring vegetation types (karoo, grassland, savanna, renosterveld) more than
like cropland. So natural points of other bioregions are added to the bad end:
  near  other-bioregion natural points within 50 km of a bioregion-20 point
        (thicket-block extraction + national block sample)
  all   a random 5,000 of all other-bioregion natural points (national sample)
Scored on the 2,353 plots and the 1,500 cropland probes, as in 01 / 09.
Output: v8/results/other_bioregions_thicket.json
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import lib
from lib import EMB, metrics

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
spec8 = importlib.util.spec_from_file_location("gb", lib.HERE / "08_good_vs_bad.py")
gb = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(gb)
OUT = lib.HERE / "results"


def main():
    d = lib.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    Zq, xyq = d.probes()
    rng = np.random.default_rng(lib.SEED)
    T_all = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    Nn = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    oth = pd.concat([T_all[(T_all["set"] == "national") & (T_all["role"] == "good") & (T_all["bioregion_id"] != 20)],
                     Nn[(Nn["role"] == "good") & (Nn["bioregion_id"] != 20)]])
    oth = oth.drop_duplicates(subset=["x", "y"]).reset_index(drop=True)
    Zo = d.W(oth[EMB].to_numpy(np.float32))
    xyo = oth[["x", "y"]].to_numpy()
    dn, _ = cKDTree(np.vstack([d.xy_g, d.xy_b])).query(xyo)
    near = np.flatnonzero(dn < 50_000)
    near = near if len(near) <= 5000 else rng.choice(near, 5000, replace=False)
    allo = rng.choice(len(Zo), min(5000, len(Zo)), replace=False)
    print(f"other-bioregion naturals: near {len(near)} (bioregions "
          f"{sorted(oth.loc[near, 'bioregion_id'].astype(int).unique().tolist())}), all-sample {len(allo)}")

    st = -d.good["iav"].to_numpy()
    G25 = np.flatnonzero(st >= np.quantile(st, 0.75))
    U10 = np.flatnonzero(st <= np.quantile(st, 0.10))
    allg = np.arange(len(d.Zg))

    def run(gi, bnat=None, ext=None):
        gi = np.setdiff1d(gi, bnat) if bnat is not None else gi
        BZ, Bxy = d.Zb, d.xy_b
        if bnat is not None:
            BZ, Bxy = np.vstack([BZ, d.Zg[bnat]]), np.vstack([Bxy, d.xy_g[bnat]])
        if ext is not None:
            BZ, Bxy = np.vstack([BZ, Zo[ext]]), np.vstack([Bxy, xyo[ext]])
        return sel.score_config(Zq, xyq, d.Zg[gi], d.xy_g[gi], BZ, Bxy, "global", lines=("lda",))

    def evaluate(v):
        m = metrics(d.cls, v[:n_plot], v[n_plot:])
        m["bacc3"] = lib.ordinal_bacc(d.cls, v[:n_plot], fold, xy=d.xy_p)
        return {k: round(float(m[k]), 4) for k in ("auc_is", "auc_im", "auc_ms", "rho3", "bacc3",
                                                   "auc_int_vs_conv", "auc_sev_vs_conv")}

    cfg = {"all natural vs converted (current)": run(allg),
           "all natural vs converted + other-bioregion naturals (near)": run(allg, None, near),
           "all natural vs converted + other-bioregion naturals (all)": run(allg, None, allo),
           "stable quarter vs converted + 10% most variable": run(G25, U10),
           "stable quarter vs converted + other (near)": run(G25, None, near),
           "stable quarter vs converted + 10% most variable + other (near)": run(G25, U10, near)}
    res = {}
    for name, sc in cfg.items():
        for k in ("dor", "lda"):
            res[f"{name} | {k}"] = evaluate(sc[k])
    # two-stage with the plain-pool gate (threshold as in 09)
    ci = np.setdiff1d(np.flatnonzero(d.bad["cultivated_test"].to_numpy().astype(bool)), d.conv_probe)
    gi = rng.choice(len(d.Zg), min(4000, len(d.Zg)), replace=False)
    Tn = sel.score_config(np.vstack([d.Zg[gi], d.Zb[ci]]), np.vstack([d.xy_g[gi], d.xy_b[ci]]),
                          d.Zg, d.xy_g, d.Zb, d.xy_b, "global", lines=())["dor"]
    yn = np.r_[np.ones(len(gi), bool), np.zeros(len(ci), bool)]
    thr = gb.youden(Tn[np.isfinite(Tn)], yn[np.isfinite(Tn)])
    T = cfg["all natural vs converted (current)"]["dor"]
    for name in ("stable quarter vs converted + 10% most variable",
                 "stable quarter vs converted + 10% most variable + other (near)",
                 "all natural vs converted + other-bioregion naturals (near)"):
        C = cfg[name]["dor"]
        O = np.where(T >= thr, 10.0 + np.where(np.isfinite(C), C, T), T)
        res[f"two-stage: gate, then {name} | dor"] = evaluate(O)
    (OUT / "other_bioregions_thicket.json").write_text(json.dumps(res, indent=1))
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(pd.DataFrame(res).T.to_string())


if __name__ == "__main__":
    main()
