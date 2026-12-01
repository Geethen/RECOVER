"""Does the monotone spline calibration of the DoR change anything the method decides?

National sample, 2022, bioregion scope, deployed DoR (dor_bio, lo_bio, hi_bio) in the reported bioregions.
Raw DoR vs the spline-rescaled DoR (spline.calibrate with the deployed bio knots):
  * per bioregion: AUC stable references vs converted points; Youden threshold; class of every point
    (near-natural: lo > thr, severely degraded: hi < thr, else indeterminate); decisive share
  * the threshold on the rescaled scale is the rescaled raw threshold (Youden picks the same cut)
  * spread: IQR of old fields, references, converted points on each scale

Inputs: results/oldfield_scores_national_2022.parquet, results/oldfield_scores_calibration_2022.json
Outputs: results/spline_invariance.json, results/figures/figS_spline_invariance.png
Run: pixi run python workflow/sensitivity/spline_invariance.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import spline
import paths
import shared

d = pd.read_parquet(paths.RESULTS / "oldfield_scores_national_2022.parquet")
d = d[d.reported & d.dor_bio.notna()].copy()
kn = json.loads((paths.RESULTS / "oldfield_scores_calibration_2022.json").read_text())["x_values_bio"]
f = lambda v: spline.calibrate(np.asarray(v, float), kn)  # noqa: E731
for c in ("dor", "lo", "hi"):
    d[f"{c}_s"] = f(d[f"{c}_bio"])

ref = (d.role == "good") & d.stable
conv = d.role == "bad"
old = d.role == "unlabelled"


def youden(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    fpr, tpr, t = roc_curve(y, np.r_[pos, neg])
    return t[np.argmax(tpr - fpr)]


rows, same, tot = [], 0, 0
for b, g in d.groupby("bioregion_id"):
    r, c = g[ref.loc[g.index]], g[conv.loc[g.index]]
    if len(r) < 35 or len(c) < 35:
        continue
    out = {"bioregion": int(b)}
    cls = {}
    for sc, (v, lo, hi) in {"raw": ("dor_bio", "lo_bio", "hi_bio"), "spline": ("dor_s", "lo_s", "hi_s")}.items():
        y = np.r_[np.ones(len(r)), np.zeros(len(c))]
        out[f"auc_{sc}"] = roc_auc_score(y, np.r_[r[v], c[v]])
        t = youden(r[v].to_numpy(), c[v].to_numpy())
        out[f"thr_{sc}"] = float(t)
        k = np.where(g[lo] > t, 2, np.where(g[hi] < t, 0, 1))
        cls[sc] = k
        o = old.loc[g.index].to_numpy()
        out[f"decisive_old_{sc}"] = float((k[o] != 1).mean()) if o.any() else np.nan
    out["thr_raw_rescaled"] = float(f([out["thr_raw"]])[0])
    out["class_agree"] = float((cls["raw"] == cls["spline"]).mean())
    same += int((cls["raw"] == cls["spline"]).sum()); tot += len(g)
    rows.append(out)
R = pd.DataFrame(rows)


def iqr(x):
    q = np.percentile(x, [25, 75]); return float(q[1] - q[0])


spread = {grp: {"raw_median": float(d.loc[m, "dor_bio"].median()), "raw_iqr": iqr(d.loc[m, "dor_bio"]),
                "spline_median": float(d.loc[m, "dor_s"].median()), "spline_iqr": iqr(d.loc[m, "dor_s"])}
          for grp, m in {"references": ref, "converted": conv, "old_fields": old}.items()}
res = {"n_bioregions": len(R), "max_abs_auc_diff": float((R.auc_raw - R.auc_spline).abs().max()),
       "max_abs_thr_diff_vs_rescaled_raw": float((R.thr_spline - R.thr_raw_rescaled).abs().max()),
       "class_agreement_all_points": same / tot,
       "max_abs_decisive_old_diff": float((R.decisive_old_raw - R.decisive_old_spline).abs().max()),
       "spread": spread, "knots_bio": kn, "per_bioregion": R.to_dict("records")}
(paths.RESULTS / "spline_invariance.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "per_bioregion"}, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
# article palette (figures/main_figures.py): near-natural teal, severely degraded brown;
# old fields purple (old-field density)
cols = {"references": "#01665E", "converted": "#A6611A", "old_fields": "#6A51A3"}
labs = {"references": "Stable references", "converted": "Converted points", "old_fields": "Old fields"}
for i, (a, (v, lab)) in enumerate(zip(ax, [("dor_bio", "Degree of regeneration (raw)"),
                                            ("dor_s", "Degree of regeneration (rescaled)")])):
    lo_, hi_ = np.nanpercentile(d[v], [0.5, 99.5])
    bins = np.linspace(lo_, hi_, 60)
    for grp, m in {"references": ref, "converted": conv, "old_fields": old}.items():
        a.hist(d.loc[m, v], bins=bins, density=True, histtype="step", lw=1.3, color=cols[grp], label=labs[grp])
        a.axvline(d.loc[m, v].median(), color=cols[grp], lw=0.8, ls="--")
    a.set_xlabel(lab, fontsize=8); a.set_yticks([]); a.tick_params(labelsize=7)
    a.text(-0.02, 1.02, "ab"[i], transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
ax[0].set_ylabel("Density", fontsize=8)
ax[1].legend(frameon=False, fontsize=7, loc="upper center")
fig.tight_layout()
fig.savefig(paths.FIGURES / "figS_spline_invariance.png", dpi=300)
