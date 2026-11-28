"""Post-hoc drivers of old-field condition (user, 2026-10-25): estimate first, explain afterwards.

The reported class (2022; reported bioregions; scope deploy.REPORT_SCOPE via 61_ecology_summaries.py: the bioregion
class since 2026-11-12, before that the hybrid "local where available, else bioregion", V8_REPORT_SCOPE=hyb) is aggregated to the 1 km cells
of 41_ and related to covariates that are not inputs of the DoR (63a_driver_covariates.py): natural land within 2 km
(seed sources, landscape context), mean annual precipitation and temperature (CHELSA V2.1 since 2026-11-21, before WorldClim V1), fire frequency 2001-2022 and slope (GEM-15 since 2026-11-21, before SRTM).
Per biome (cells with >= 10 scored old-field pixels):
  1. Spearman correlation of each covariate with the cell's near-natural share;
  2. the near-natural share (pixel-weighted) in covariate quintiles;
  3. a binomial GLM (logit link; near-natural pixels of n scored pixels per cell) on the standardised covariates,
     with 95% intervals from a bootstrap of 50 km blocks (200 draws), to allow for spatial autocorrelation.
Associations only: covariates co-vary with land-use history (when and how long a field was cultivated), which is
unknown, and the embeddings carry some landscape context. Output: results/drivers.json, figures/paper/figS_drivers.
Run: pixi run python v8/63_drivers.py
"""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

import lib

R = lib.HERE / "results"
COV = ["nat_2km", "map_mm", "mat_c", "fire_n", "slope_deg"]
LAB = {"nat_2km": "Natural land within 2 km (share)", "map_mm": "Mean annual precipitation (mm)",
       "mat_c": "Mean annual temperature (°C)", "fire_n": "Years burnt, 2001–2022", "slope_deg": "Slope (°)"}
MIN_PX, NBOOT, BLOCK = 10, 200, 50_000.0
# 2026-11-21 (user): climate from CHELSA V2.1 and slope from GEM-15 (63b_); V8_DRIVER_COV=driver_covariates_worldclim_srtm
# with V8_DRIVER_TAG=_wc reruns the earlier WorldClim / SRTM version (results/drivers_wc.json, figS_drivers_wc).
COVFILE = os.environ.get("V8_DRIVER_COV", "driver_covariates")
TAG = os.environ.get("V8_DRIVER_TAG", "")
_s = importlib.util.spec_from_file_location("es", lib.HERE / "61_ecology_summaries.py")
es = importlib.util.module_from_spec(_s)
_s.loader.exec_module(es)


def cells():
    d = es.load()
    d = d[d.reported & (d.cls_rep_2022 != "no_data")]
    xy = es.hs.read_px("v8_local/2022_*.parquet", ["pid", "cell_x", "cell_y"])
    d = d.merge(xy, on="pid", how="inner")
    d["nn"] = d.cls_rep_2022 == "good"
    d["sd"] = d.cls_rep_2022 == "poor"
    d["nn_pos"] = d.nn & d.pos
    g = d.groupby(["cell_x", "cell_y"])
    c = pd.DataFrame({"n": g.size(), "k_nn": g.nn.sum(), "k_sd": g.sd.sum(),
                      "n_pos": g.pos.sum(), "k_nn_pos": g.nn_pos.sum(),
                      "biome": g.biome.first(), "bioregion_id": g.bioregion_id.first()}).reset_index()
    cov = pd.read_parquet(lib.HERE / "data" / f"{COVFILE}.parquet")
    c = c.merge(cov, on=["cell_x", "cell_y"], how="inner")
    return c[(c.n >= MIN_PX) & c[COV].notna().all(axis=1)].reset_index(drop=True)


def glm(x, n, k):
    X = np.r_[x, x]
    y = np.r_[np.ones(len(x)), np.zeros(len(x))]
    w = np.r_[k, n - k].astype(float)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(X, y, sample_weight=w)
    return m.coef_[0]


def main():
    c = cells()
    out = {"n_cells": int(len(c)), "biomes": {}}
    for bm, x in c.groupby("biome"):
        if len(x) < 200:
            continue
        share = x.k_nn / x.n
        o = {"n_cells": int(len(x)), "near_natural_share": round(float(x.k_nn.sum() / x.n.sum()), 4),
             "spearman": {v: round(float(stats.spearmanr(x[v], share).statistic), 3) for v in COV},
             "quintiles": {}}
        for v in COV:
            q = pd.qcut(x[v].rank(method="first"), 5, labels=False)
            o["quintiles"][v] = [{"mid": round(float(x[v][q == i].median()), 3),
                                  "nn_share": round(float(x.k_nn[q == i].sum() / x.n[q == i].sum()), 4)}
                                 for i in range(5)]
        Z = ((x[COV] - x[COV].mean()) / x[COV].std()).to_numpy()
        b0 = glm(Z, x.n.to_numpy(), x.k_nn.to_numpy())
        blk = (np.floor(x.cell_x * 1000 / BLOCK) * 1e6 + np.floor(x.cell_y * 1000 / BLOCK)).to_numpy()
        ub = np.unique(blk)
        rng = np.random.default_rng(lib.SEED)
        bs = []
        for _ in range(NBOOT):
            pick = rng.choice(ub, len(ub), replace=True)
            idx = np.concatenate([np.flatnonzero(blk == u) for u in pick])
            bs.append(glm(Z[idx], x.n.to_numpy()[idx], x.k_nn.to_numpy()[idx]))
        bs = np.array(bs)
        o["glm_odds_ratio_per_sd"] = {v: {"or": round(float(np.exp(b0[i])), 3),
                                          "lo": round(float(np.exp(np.quantile(bs[:, i], 0.025))), 3),
                                          "hi": round(float(np.exp(np.quantile(bs[:, i], 0.975))), 3),
                                          "sd": round(float(x[v].std()), 3)} for i, v in enumerate(COV)}
        o["n_blocks"] = int(len(ub))
        out["biomes"][bm] = o
        print(bm, json.dumps(o["glm_odds_ratio_per_sd"]), flush=True)
    (R / f"drivers{TAG}.json").write_text(json.dumps(out, indent=1))
    figure(out)


def figure(out):
    _s2 = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
    pf = importlib.util.module_from_spec(_s2)
    _s2.loader.exec_module(pf)
    plt = pf.plt
    bms = list(out["biomes"])
    fig, axs = plt.subplots(1, len(COV), figsize=(183 * pf.MM, 52 * pf.MM), sharey=True)
    cols = plt.get_cmap("tab10")
    for j, v in enumerate(COV):
        ax = axs[j]
        for i, bm in enumerate(bms):
            q = out["biomes"][bm]["quintiles"][v]
            ax.plot([r["mid"] for r in q], [100 * r["nn_share"] for r in q], "-o", ms=2, lw=0.8, color=cols(i),
                    label=bm if j == 0 else None)
        ax.set_xlabel(LAB[v], fontsize=6)
        ax.tick_params(labelsize=6)
    axs[0].set_ylabel("Near-natural share of old fields (%)", fontsize=6)
    fig.legend(loc="upper center", ncol=min(5, len(bms)), fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(top=0.82, bottom=0.22, wspace=0.12, left=0.07, right=0.99)
    pf.save(fig, f"figS_drivers{TAG}")


if __name__ == "__main__":
    main()
