"""Why the v8 categories score alike, and score variants that spread them (2025, national sample points).

The deployed score averages three end-member DoRs. Each is m_bad / (m_good + m_bad) on the same good pool.
Variants, all from the same kNN distances (no refit, nothing learned from the categories):
  v8          deployed: mean of conv / adj / NIAPS DoRs
  conv        converted-land DoR alone
  conv_scaled conv with each pool's distance divided by that pool's own spread (median within-pool
              k-NN distance, refs within 3 km excluded): a heterogeneous pool (built-up, mixed cropland)
              no longer looks "far" from everything
  conv_pow    k-NN density-ratio posterior 1 / (1 + (m_good / m_bad)^d), d = intrinsic dimension of the
              bioregion's good pool (Levina-Bickel MLE, k = 25). Same ranking as conv, stretched to 0..1
  conv_scaled_pow  both
  anchored    conv rescaled per bioregion so the median cropland point = 0 and the median stable natural
              = 1 (clipped to [-0.25, 1.25] for plotting only). Same ranking as conv
Measured per bioregion (deploy.SKIP left out): medians of natural / cropland / built-up / abandoned points,
AUC natural-vs-cropland, natural-vs-built-up, abandoned-vs-cropland, and the gap natural - cropland in IQR
units (median difference / pooled IQR) as a scale-free separation.
Output: v8/results/separability_2025.json, v8/figures/separability_2025.png
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import deploy
import lib
from lib import EMB

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

YEAR = 2025
N = deploy.national(YEAR)
C = pd.read_parquet(lib.HERE / "results" / f"national_scored_{YEAR}.parquet")
C["grp"] = np.where(C["role"] == "good", "natural", np.where(C["role"] == "unlabelled", "abandoned",
                    np.where(C["cultivated_test"].astype(bool), "cropland", "built-up")))
C = C[~C["bioregion_id"].isin(list(deploy.SKIP)) & C["dor"].notna()].reset_index(drop=True)
oth_u = deploy.unit_rows(N[EMB].to_numpy(np.float32))
rng = np.random.default_rng(0)


def pool_spread(pool, n=1500):
    Z, xy, _ = pool
    i = rng.choice(len(Z), min(n, len(Z)), replace=False)
    return float(np.nanmedian(deploy.knn_mean(np.ascontiguousarray(Z[i]), xy[i], pool)))


def intrinsic_dim(Z, k=25, n=1500):
    i = rng.choice(len(Z), min(n, len(Z)), replace=False)
    D = np.sqrt(np.maximum(2 - 2 * Z[i] @ Z.T, 0))          # Euclidean on unit rows
    D[np.arange(len(i)), i] = np.inf
    T = np.sort(np.partition(D, k, axis=1)[:, :k], axis=1)
    T = np.maximum(T, 1e-9)
    inv = np.log(T[:, -1:] / T[:, :-1]).mean(1)
    return float(1 / np.mean(inv))


out, frames = {}, []
for b, d in C.groupby("bioregion_id"):
    m = deploy.build(N, int(b), YEAR, oth_u=oth_u)
    if isinstance(m, str):
        continue
    sg, sc = pool_spread(m.pools["good"]), pool_spread(m.pools["conv"])
    dim = intrinsic_dim(m.pools["good"][0])
    mg = d["m_good"].to_numpy(float)
    dc = d["dor_conv"].to_numpy(float)
    mb = dc * mg / (1 - dc)                                   # back out m_conv from the conv DoR
    r = (mb / sc) / (mg / sg)
    v = pd.DataFrame({"grp": d["grp"].to_numpy(), "bioregion": int(b), "v8": d["dor"].to_numpy(), "conv": dc,
                      "conv_scaled": r / (1 + r), "conv_pow": 1 / (1 + (mg / mb) ** dim),
                      "conv_scaled_pow": 1 / (1 + r ** -dim)})
    lo, hi = np.nanmedian(dc[v.grp == "cropland"]), np.nanmedian(dc[(v.grp == "natural").to_numpy()])
    v["anchored"] = (dc - lo) / (hi - lo)
    frames.append(v)
    out[int(b)] = {"spread_good": sg, "spread_conv": sc, "intrinsic_dim": dim}
V = pd.concat(frames, ignore_index=True)
VARS = ["v8", "conv", "conv_scaled", "conv_pow", "conv_scaled_pow", "anchored"]


def auc(d, a, b, s):
    x = d[d.grp.isin([a, b])].dropna(subset=[s])
    return roc_auc_score(x.grp == a, x[s]) if x.grp.nunique() == 2 and len(x) > 40 else np.nan


rows = []
for b, d in V.groupby("bioregion"):
    for s in VARS:
        med = d.groupby("grp")[s].median()
        iqr = d.groupby("grp")[s].quantile(.75) - d.groupby("grp")[s].quantile(.25)
        rows.append({"bioregion": b, "score": s, **{f"med_{g}": med.get(g, np.nan) for g in
                                                     ("natural", "abandoned", "built-up", "cropland")},
                     "auc_nat_crop": auc(d, "natural", "cropland", s), "auc_nat_built": auc(d, "natural", "built-up", s),
                     "auc_aband_crop": auc(d, "abandoned", "cropland", s),
                     "gap_iqr": (med.get("natural") - med.get("cropland")) / np.nanmean([iqr.get("natural"), iqr.get("cropland")])})
R = pd.DataFrame(rows)
S = R.groupby("score").median(numeric_only=True).drop(columns="bioregion").loc[VARS]
pd.set_option("display.width", 220)
print(S.round(3).to_string())
print("intrinsic dim (median over bioregions):", round(np.median([o["intrinsic_dim"] for o in out.values()]), 1),
      "| conv spread / good spread:", round(np.median([o["spread_conv"] / o["spread_good"] for o in out.values()]), 2))
(lib.HERE / "results" / f"separability_{YEAR}.json").write_text(json.dumps(
    {"summary_median_over_bioregions": S.reset_index().to_dict("records"), "per_bioregion_pools": out}, indent=1, default=float))

fig, ax = plt.subplots(1, len(VARS), figsize=(16, 3.8), sharey=False)
cols = {"natural": "#1baf7a", "abandoned": "#2a78d6", "built-up": "#8a8984", "cropland": "#eb6834"}
for a, s in zip(ax, VARS):
    data = [V.loc[V.grp == g, s].dropna().clip(-0.25, 1.25) for g in cols]
    bp = a.boxplot(data, patch_artist=True, showfliers=False, whis=(5, 95), widths=0.6,
                   medianprops={"color": "#0b0b0b"})
    for p, c in zip(bp["boxes"], cols.values()):
        p.set_facecolor(c)
    a.set_xticks(range(1, 5), list(cols), rotation=30, fontsize=8)
    a.set_title(s, fontsize=9)
    a.grid(axis="y", color="#e6e5e1")
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Score variants on the national sample points, {YEAR} (boxes: IQR, whiskers 5-95%)", fontsize=10)
fig.tight_layout()
fig.savefig(lib.HERE / "figures" / f"separability_{YEAR}.png", dpi=150)
