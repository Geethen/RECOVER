"""Validation figure: how well the DoR separates untransformed land from cropland, and agrees with experts.

  a  untransformed vs cropland separation per reported bioregion (horizontal dot plot, sorted by DoR AUC), out of
     fold (knndm folds, TWCV-weighted AUC, 10 km cell bootstrap 95% CI): DoR against the simpler score. Each
     bioregion is scored with the setting its outer fold of the nested tuning chose without it
     (evaluation/nested_auc_by_bioregion.py); open markers = caveat bioregions with an unreliable test (TWCV ESS < 0.3)
  b  Albany Thicket expert test points (not training plots), 2022: DoR by consensus class;
     results/expert_years_scores.parquet (evaluation/expert_points.py); neutral slate ramp (not the condition colours)
     The expert points are not public: without results/expert_years_scores.parquet panel b says so and stays empty.
Colours and helpers come from figures/main_figures.py.

Inputs: results/tuning/nested_v3/fig5a_nested_outer.parquet, results/expert_years_scores.parquet,
        results/expert_years.json, data/bioregion_names.csv
Outputs: results/figures/fig5_validation.{pdf,png}
Run: pixi run python workflow/figures/fig_validation.py
"""
import json

import numpy as np
import pandas as pd

import paths
import shared

pf = paths.load_script("figures/main_figures.py", "pf")
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
C_DOR, C_BASE = "#2F4858", "#9A978F"
CLS_C = {"intact": pf.C_GOOD, "moderate": "#9C9A6A", "severe": pf.C_POOR, "transformed": "#5E5A52"}   # green -> brown
CLS_NAME = {"intact": "Intact", "moderate": "Moderate", "severe": "Severe", "transformed": "Transformed"}


def main():
    fig = plt.figure(figsize=(183 * MM, 112 * MM))
    # a ------------------------------------------------------------------
    ax = fig.add_axes([0.205, 0.095, 0.27, 0.80])
    # nested outer-fold AUCs: each bioregion scored with the setting its outer fold of the nested cross-validation
    # chose without it (evaluation/nested_auc_by_bioregion.py --deployed)
    n = pd.read_parquet(paths.TUNING / "nested_v3" / "fig5a_nested_outer.parquet")
    n = n[n.setting == "nested"]
    d = pd.concat([pd.DataFrame({"region": n.bioregion.astype(str), "rule": rule, "auc_twcv": n[c],
                                 "ci_lo": n[c + "_ci_lo"], "ci_hi": n[c + "_ci_hi"]})
                   for rule, c in (("dor", "auc_crop"), ("baseline", "base_crop"))], ignore_index=True)
    d = d[d.auc_twcv.notna()]
    w = d.pivot(index="region", columns="rule", values="auc_twcv")
    lo = d.pivot(index="region", columns="rule", values="ci_lo")
    hi = d.pivot(index="region", columns="rule", values="ci_hi")
    w = w.drop(index="20-thicket-blocks", errors="ignore")                      # the reported bioregions only
    # caveat bioregions with an (unreliable) test, TWCV ESS < 0.3 (scorer.CAVEAT): open markers
    c4 = d[d.region.isin(["11", "86"])]                                        # scorer.CAVEAT, ESS < 0.3
    w, lo, hi = (x.drop(index=["11", "86"], errors="ignore") for x in (w, lo, hi))
    cw = c4.pivot(index="region", columns="rule", values="auc_twcv")[["dor", "baseline"]]
    w = pd.concat([w, cw])
    lo = pd.concat([lo, c4.pivot(index="region", columns="rule", values="ci_lo")])
    hi = pd.concat([hi, c4.pivot(index="region", columns="rule", values="ci_hi")])
    cav = set(cw.index.astype(str))
    med_v, med_b = w.dor.median(), w.baseline.median()      # medians over every tested bioregion, caveat ones included
    w = w.sort_values("dor")
    y = np.arange(len(w))                                                       # best DoR at the top
    for i, r in enumerate(w.index):
        ax.plot([w.loc[r, "baseline"], w.loc[r, "dor"]], [i, i], color=GRID, lw=1.2, zorder=1)
    for sel, face in ((~w.index.astype(str).isin(cav), C_DOR), (w.index.astype(str).isin(cav), "white")):
        ws, ys = w[sel], y[sel]
        ax.errorbar(ws.dor, ys, xerr=[ws.dor - lo.loc[ws.index, "dor"], hi.loc[ws.index, "dor"] - ws.dor], fmt="o", ms=3,
                    color=C_DOR, mfc=face, mec=C_DOR, ecolor=C_DOR, elinewidth=0.6, capsize=0, zorder=3)
    ax.scatter(w.baseline, y, s=8, color=C_BASE, zorder=2)
    nm = pd.read_csv(paths.BIOREGION_NAMES)
    nm = dict(zip(nm.bioregion_id.astype(str), nm.bioregion.str.replace(" Bioregion", "", regex=False)))
    nm["20-thicket-blocks"] = "Albany Thicket (expert blocks)"
    nm["20"] = "Albany Thicket / Sub-Esc. Savanna"
    ax.set_yticks(y, [nm.get(str(r), str(r)) + (" *" if str(r) in cav else "") for r in w.index], fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(w) - 0.3)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Untransformed vs cropland AUC (nested, out of fold)")
    ax.set_xlim(0.7, 1.005)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0], ["0.70", "0.80", "0.90", "1.00"])
    ax.xaxis.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="-", lw=0.6, mfc=C_DOR, mec=C_DOR, color=C_DOR, ms=3),
         plt.Line2D([], [], marker="o", ls="", mfc=C_BASE, mec=C_BASE, ms=2.5),
         plt.Line2D([], [], marker="o", ls="-", lw=0.6, mfc="white", mec=C_DOR, color=C_DOR, ms=3)]
    fig.legend(h, [f"DoR (median {med_v:.3f})", f"Simpler score (median {med_b:.3f})",
                   "* DoR, unreliable test (caveat)"],
               loc="upper left", bbox_to_anchor=(0.005, 0.965), fontsize=6, handlelength=1.6, labelspacing=0.3,
               borderaxespad=0, handletextpad=0.5)
    fig.text(0.005, 0.995, "a", fontsize=8, fontweight="bold", ha="left", va="top", color=INK)

    # b ------------------------------------------------------------------
    ax = fig.add_axes([0.63, 0.16, 0.345, 0.74])
    fig.text(0.545, 0.995, "b", fontsize=8, fontweight="bold", ha="left", va="top", color=INK)
    f = paths.RESULTS / "expert_years_scores.parquet"
    if not f.exists():
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Expert points not public\n(run evaluation/expert_points.py with them)", ha="center",
                va="center", fontsize=6, color=INK2, transform=ax.transAxes)
        print(f"{f} not found: panel b left empty")
    else:
        e = pd.read_parquet(f)
        e = e[(e.set == "test") & (e.year == 2022)]
        order = ["intact", "moderate", "severe", "transformed"]
        rng = np.random.default_rng(0)
        vals = [e.loc[e.consensus == c, "dor"].to_numpy() for c in order]
        for i, (c, v) in enumerate(zip(order, vals)):          # raw points behind the boxes
            ax.scatter(i + rng.uniform(-0.3, 0.3, len(v)), v, s=1.0, color=CLS_C[c], alpha=0.45, lw=0, zorder=2)
        ax.boxplot(vals, positions=range(4), widths=0.5, whis=(2.5, 97.5), showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "none", "edgecolor": "black", "lw": 0.7},
                   medianprops={"color": "black", "lw": 1.3}, whiskerprops={"color": "black", "lw": 0.6},
                   capprops={"color": "black", "lw": 0.6}, zorder=3)
        ax.set_xticks(range(4), [f"{CLS_NAME[c]}\nn = {(e.consensus == c).sum()}" for c in order], fontsize=6)
        ax.set_xlabel("Expert class")
        ax.set_ylabel("Degree of regeneration (DoR), 2022")
        ax.yaxis.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ex = json.loads((paths.RESULTS / "expert_years.json").read_text())["2022"]["test"]
        ax.text(0.99, 0.98, f"M = {ex['J']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
    pf.save(fig, "fig5_validation")
    print("median AUC", w.median().round(4).to_dict())


if __name__ == "__main__":
    main()
