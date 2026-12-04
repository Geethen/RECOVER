"""Supplementary figure: expert-test agreement (M, Albany Thicket) against the sub-objectives across the tuned settings.

Reads the table and summaries written by evaluation/expert_vs_objectives.py from the nested tuning runs.

Inputs: results/tuning/nested_v3/expert_corr_table.csv, expert_corr_summary.json, expert_corr_deployed.json
Outputs: results/figures/figS_expert_corr.{png,pdf}
Run: pixi run python workflow/figures/fig_expert_correlation.py
"""
import paths
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402

RUN = paths.TUNING / "nested_v3"
OUT = paths.FIGURES
INK, INK2, MUTED, GRID = "#1a1a1a", "#4a4945", "#8f8c85", "#e6e5df"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.linewidth": 0.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
D = pd.read_csv(RUN / "expert_corr_table.csv")
# k of each row (the table keeps the row order of expert_corr.jsonl); points are coloured by k because the
# converted AUC and the decisive share cluster by k
D["k"] = [json.loads(x)["params"]["k"] for x in (RUN / "expert_corr.jsonl").read_text().splitlines() if x.strip()]
assert len(D) == 345
NORM = matplotlib.colors.LogNorm(vmin=5, vmax=100)
CMAP = plt.get_cmap("viridis_r")
S = json.loads((RUN / "expert_corr_summary.json").read_text())["corr"]
dep = json.loads((RUN / "expert_corr_deployed.json").read_text())
reg = pd.DataFrame(dep["regions"])
reg = reg[reg.bioregion != 20]
dv = {"M_plot": dep["plots_all"]["M"], **{c: float(reg[c].dropna().median()) for c in ("auc_tr", "auc_inv_w", "auc_adj", "dec")}}
dv["M_expert"] = dep["expert"]["M"]

PANELS = [("M_plot", "Training-plot M\n(Albany Thicket)"), ("auc_tr", "Converted AUC\n(median, other bioregions)"),
          ("auc_inv_w", "Invaded AUC\n(median, other bioregions)"), ("auc_adj", "Adjacent-bioregion AUC\n(median, other bioregions)"),
          ("dec", "Decisive share\n(median, other bioregions)")]
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.35), sharey=True)
for ax, (c, lab), let in zip(axs, PANELS, "abcde"):
    o = D.sort_values("k", ascending=False)      # small k drawn last, so the few small-k settings stay visible
    sc = ax.scatter(o[c], o.M_expert, s=5, c=o.k, cmap=CMAP, norm=NORM, alpha=0.8, lw=0, zorder=2)
    ts = theilslopes(D.M_expert, D[c])      # robust line: a few poor settings would pull a least-squares line
    xs = np.array([D[c].min(), D[c].max()])
    ax.plot(xs, ts[1] + ts[0] * xs, color=INK, lw=0.7, zorder=3)
    ax.scatter([dv[c]], [dv["M_expert"]], s=22, marker="D", color="white", edgecolor=INK, lw=0.9, zorder=4)
    r = S[c]
    ax.text(0.04, 0.04, f"Spearman ρ = {r['spearman']:+.2f}\n95% CI {r['ci'][0]:+.2f} to {r['ci'][1]:+.2f}", transform=ax.transAxes,
            fontsize=5.8, va="bottom", ha="left", color=INK, linespacing=1.1)
    ax.set_xlabel(lab, fontsize=6.3, linespacing=1.05)
    ax.grid(color=GRID, lw=0.4, zorder=0)
    ax.text(-0.02, 1.04, f"({let})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right", color=INK)
    ax.tick_params(labelsize=6.3)
axs[0].set_ylabel("M on the expert test points")
axs[0].set_ylim(0.565, 0.75)
h = [plt.Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=4.5),
     plt.Line2D([], [], color=INK, lw=0.7)]
fig.legend(h, ["Deployed setting (k = 25)", "Theil–Sen line"], loc="lower left", ncol=2, frameon=False,
           fontsize=6.5, bbox_to_anchor=(0.06, 0.035))
fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.36, wspace=0.12)
cax = fig.add_axes([0.62, 0.085, 0.3, 0.032])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[5, 10, 20, 35, 50, 100])
cb.ax.set_xticklabels(["5", "10", "20", "35", "50", "100"], fontsize=6)
cb.ax.minorticks_off(); cb.outline.set_linewidth(0.4)
cax.text(-0.03, 0.5, f"k of the setting (n = {len(D)})", transform=cax.transAxes, ha="right", va="center", fontsize=6.5, color=INK)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"figS_expert_corr.{ext}", dpi=400 if ext == "png" else None)
print("saved")
