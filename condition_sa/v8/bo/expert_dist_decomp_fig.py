"""Figure: which part of the DoR ranks thicket condition (user, 2026-11-28: a figure instead of a table).

Reads v8/results/expert_decomp/expert_dist_2022.parquet (expert_dist_decomp.py: deployed Albany Thicket model, 2022;
m_ref and the mean cosine distance to the k = 25 nearest points of each contrast pool, for the 1,814 expert test points
and the 2,353 training plots of the thicket condition map).
(a) ordinal M (mean over the three thicket types of the three class-pair AUCs) of the DoR, of the reference distance
    (sign flipped: closer = better) and of the distance to each contrast pool; 95% intervals from 300 bootstrap
    resamples of 10 km cells. M = 0.5: no ranking; below 0.5: the order is reversed.
(b-e) distribution of each distance by expert class (expert test points).
Writes v8/figures/paper/figS_expert_decomp.{png,pdf}. Run (from code/condition_sa):
pixi run python v8/bo/expert_dist_decomp_fig.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

V8 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V8))
import lib  # noqa: E402

_s = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)
plt, INK, INK2, MUTED, GRID = pf.plt, pf.INK, pf.INK2, pf.MUTED, pf.GRID
CLS_C = {"intact": pf.C_GOOD, "moderate": "#9C9A6A", "severe": pf.C_POOR}   # as Fig. 7b

D = pd.read_parquet(V8 / "results" / "expert_decomp" / "expert_dist_2022.parquet")
ORD = {"severe": 0, "moderate": 1, "intact": 2}
D = D[D.consensus.isin(ORD) & D.efg.isin(["AridThicket", "MesicThicket", "ValleyThicket"])].copy()
D["cls_o"] = D.consensus.map(ORD)   # not "y": that column is the map coordinate
D["neg_m_ref"] = -D.m_ref
D["cell"] = (D.x // 10000).astype(int).astype(str) + "_" + (D.y // 10000).astype(int).astype(str)

ROWS = [("dor", "DoR"), ("neg_m_ref", "Distance to reference points\n(closer = higher)"),
        ("m_conv", "Distance to converted land"), ("m_adj", "Distance to adjacent bioregions"),
        ("m_niaps", "Distance to invaded land")]


def M(x, c):
    out = []
    for _, g in x.groupby("efg"):
        a = []
        for lo, hi in [(0, 1), (0, 2), (1, 2)]:
            s = g[g.cls_o.isin([lo, hi])]
            a.append(roc_auc_score(s.cls_o == hi, s[c]))
        out.append(np.mean(a))
    return float(np.mean(out))


def m_ci(x, c, n=300, seed=1):
    rng = np.random.default_rng(seed)
    grp = {k: g for k, g in x.groupby("cell")}
    cells = np.array(list(grp))
    b = [M(pd.concat([grp[k] for k in rng.choice(cells, len(cells))]), c) for _ in range(n)]
    return M(x, c), np.percentile(b, 2.5), np.percentile(b, 97.5)


res = {st: {c: m_ci(D[D.set == st], c) for c, _ in ROWS} for st in ("test", "train")}

fig = plt.figure(figsize=(7.2, 3.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], left=0.2, right=0.99, top=0.83, bottom=0.14, wspace=0.3)
ax = fig.add_subplot(gs[0])
y = np.arange(len(ROWS))
ax.axvspan(0.0, 0.5, color="#f1efe9", zorder=0, lw=0)
ax.axvline(0.5, color=MUTED, lw=0.6, ls="--", zorder=1)
for st, dy, mk, fc, lab in (("test", -0.13, "o", INK, "Expert test points (n = 1,814)"),
                             ("train", 0.13, "o", "white", "Training plots (n = 2,353)")):
    v = np.array([res[st][c] for c, _ in ROWS])
    ax.errorbar(v[:, 0], y + dy, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, ms=3.6, mfc=fc, mec=INK,
                ecolor=INK, elinewidth=0.7, capsize=0, lw=0, zorder=3, label=lab)
ax.set_yticks(y)
ax.set_yticklabels([lab for _, lab in ROWS], fontsize=6.5, color=INK)
ax.set_ylim(len(ROWS) - 0.5, -0.6)
ax.set_xlim(0.1, 0.9)
ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
ax.set_xlabel("M (ranking of intact > moderately > severely degraded)", fontsize=6.5)
ax.text(0.3, len(ROWS) - 0.62, "order reversed", ha="center", va="bottom", fontsize=6, color=INK2, style="italic")
ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.04), ncol=1, frameon=False, fontsize=6.3, handletextpad=0.3)
ax.text(-0.02, 1.17, "(a)", transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom", color=INK)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

sub = gs[1].subgridspec(1, 4, wspace=0.55)
T = D[D.set == "test"]
for i, ((c, lab), let) in enumerate(zip(ROWS[1:], "bcde")):
    a = fig.add_subplot(sub[i])
    col = "m_ref" if c == "neg_m_ref" else c
    data = [T.loc[T.consensus == k, col].to_numpy() for k in ("intact", "moderate", "severe")]
    bp = a.boxplot(data, widths=0.6, whis=(2.5, 97.5), showfliers=False, patch_artist=True,
                   medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(color=MUTED, lw=0.6),
                   capprops=dict(lw=0), boxprops=dict(lw=0.5, color=MUTED))
    for p, k in zip(bp["boxes"], ("intact", "moderate", "severe")):
        p.set_facecolor(CLS_C[k])
        p.set_alpha(0.85)
    a.set_xticks([1, 2, 3])
    a.set_xticklabels(["I", "M", "S"], fontsize=6.2)
    a.tick_params(labelsize=6.2)
    a.set_title({"neg_m_ref": "Reference\npoints", "m_conv": "Converted\nland", "m_adj": "Adjacent\nbioregions",
                 "m_niaps": "Invaded\nland"}[c], fontsize=6.5, color=INK, pad=3, linespacing=1.05)
    a.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    if i == 0:
        a.set_ylabel("Mean cosine distance to the 25 nearest\npoints of the pool (expert test points)", fontsize=6.3)
        a.set_xlabel("I intact, M moderately, S severely degraded", fontsize=6.0, loc="left", labelpad=3)
    a.text(-0.08, 1.17, f"({let})", transform=a.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom", color=INK)

out = lib.HERE / "figures" / "paper"
for ext in ("png", "pdf"):
    fig.savefig(out / f"figS_expert_decomp.{ext}", dpi=400 if ext == "png" else None)
for st in res:
    print(st, {c: tuple(round(v, 3) for v in res[st][c]) for c, _ in ROWS})
