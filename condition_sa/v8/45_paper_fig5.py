"""Fig 6 of the paper (2026-10-18, redesigned 2026-10-24; polished 2026-10-24): how good is the DoR condition score (bioregion scope).

  a  natural vs cropland separation per reported bioregion (horizontal dot plot, sorted by DoR AUC), out of fold
     (knndm folds, TWCV-weighted AUC, 10 km cell bootstrap 95% CI): DoR against the simpler score;
     25_deploy_all_bioregions.py, results/deploy_all_bioregions_v3_oofw_reference_unoptimised.parquet
  b  Albany Thicket expert test points (not training plots), 2022: DoR by consensus class;
     results/expert_years_scores.parquet (27_expert_years.py); neutral slate ramp (not the condition colours)
  c  ranking of the thicket condition classes, M = mean of the three class-pair AUCs, mean over the three thicket
     EFGs: independent test points (HCAS-style score, 2025 only; DoR) and map sample (DoR; SBAPP supervised RF
     ceiling), 2022 and 2025 joined by a line (35_hcas.py, 27_expert_years.py, national/17_rank_rf_vs_v8.py)
Colours and helpers come from 44_paper_figures.py. Run: pixi run python v8/45_paper_fig5.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import lib

_s = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
C_V8, C_BASE = "#2F4858", "#9A978F"
CLS_C = {"intact": pf.C_GOOD, "moderate": "#9C9A6A", "severe": pf.C_POOR, "transformed": "#5E5A52"}   # green -> brown
CLS_NAME = {"intact": "Intact", "moderate": "Moderate", "severe": "Severe", "transformed": "Transformed"}


def main():
    fig = plt.figure(figsize=(183 * MM, 112 * MM))
    # a ------------------------------------------------------------------
    ax = fig.add_axes([0.205, 0.095, 0.27, 0.80])
    # 2026-11-13: deployed settings, from bo/fig5a_eval.py (25_ hard-codes the October settings)
    # 2026-11-21 (user, "one consistent approach"): nested outer-fold AUCs instead, each bioregion scored with the
    # setting its outer fold of the nested CV chose without it (bo/fig5a_nested_outer.py). FIG5A=deployed: old panel.
    import os
    if os.environ.get("FIG5A") == "deployed":
        d = pd.read_parquet(lib.HERE / "results" / "deploy_all_bioregions_v3_oofw_nested_inv.parquet")
    else:
        # 2026-11-22: runs/nested_v3 with the invaded AUC + decisive share rule (bo/fig5a_nested_v3.py);
        # FIG5A_RUN=nested_crit1 restores the 21 Nov panel
        n = pd.read_parquet(lib.HERE / "bo" / "runs" / os.environ.get("FIG5A_RUN", "nested_v3") / "fig5a_nested_outer.parquet")
        n = n[n.setting == "nested"]
        d = pd.concat([pd.DataFrame({"region": n.bioregion.astype(str), "rule": rule, "auc_twcv": n[c],
                                     "ci_lo": n[c + "_ci_lo"], "ci_hi": n[c + "_ci_hi"]})
                       for rule, c in (("v8", "auc_crop"), ("baseline", "base_crop"))], ignore_index=True)
        d = d[d.auc_twcv.notna()]
    w = d.pivot(index="region", columns="rule", values="auc_twcv")
    lo = d.pivot(index="region", columns="rule", values="ci_lo")
    hi = d.pivot(index="region", columns="rule", values="ci_hi")
    w = w.drop(index="20-thicket-blocks", errors="ignore")                      # the reported bioregions only
    # caveat bioregions with an (unreliable) test, TWCV ESS < 0.3 (deploy.CAVEAT; 25_ V8_TAG=_caveat4): open markers
    c4 = d[d.region.isin(["11", "86"])]                                        # deploy.CAVEAT, ESS < 0.3
    w, lo, hi = (x.drop(index=["11", "86"], errors="ignore") for x in (w, lo, hi))
    cw = c4.pivot(index="region", columns="rule", values="auc_twcv")[["v8", "baseline"]]
    w = pd.concat([w, cw])
    lo = pd.concat([lo, c4.pivot(index="region", columns="rule", values="ci_lo")])
    hi = pd.concat([hi, c4.pivot(index="region", columns="rule", values="ci_hi")])
    cav = set(cw.index.astype(str))
    med_v, med_b = w.v8.median(), w.baseline.median()      # medians over every tested bioregion, caveat ones included (2026-11-07)
    w = w.sort_values("v8")
    y = np.arange(len(w))                                                       # best DoR at the top
    for i, r in enumerate(w.index):
        ax.plot([w.loc[r, "baseline"], w.loc[r, "v8"]], [i, i], color=GRID, lw=1.2, zorder=1)
    for sel, face in ((~w.index.astype(str).isin(cav), C_V8), (w.index.astype(str).isin(cav), "white")):
        ws, ys = w[sel], y[sel]
        ax.errorbar(ws.v8, ys, xerr=[ws.v8 - lo.loc[ws.index, "v8"], hi.loc[ws.index, "v8"] - ws.v8], fmt="o", ms=3,
                    color=C_V8, mfc=face, mec=C_V8, ecolor=C_V8, elinewidth=0.6, capsize=0, zorder=3)
    ax.scatter(w.baseline, y, s=8, color=C_BASE, zorder=2)
    nm = pd.read_csv(lib.HERE.parent / "national" / "data" / "summary_bioregion.csv", usecols=[0, 1])
    nm = dict(zip(nm.bioregion_id.astype(str), nm.bioregion.str.replace(" Bioregion", "", regex=False)))
    nm["20-thicket-blocks"] = "Albany Thicket (expert blocks)"
    nm["20"] = "Albany Thicket / Sub-Esc. Savanna"
    ax.set_yticks(y, [nm.get(str(r), str(r)) + (" *" if str(r) in cav else "") for r in w.index], fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(w) - 0.3)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Untransformed vs cropland AUC (nested, out of fold)" if os.environ.get("FIG5A") != "deployed"
                  else "Untransformed vs cropland AUC (out of fold)")
    ax.set_xlim(0.7, 1.005)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0], ["0.70", "0.80", "0.90", "1.00"])
    ax.xaxis.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="-", lw=0.6, mfc=C_V8, mec=C_V8, color=C_V8, ms=3),
         plt.Line2D([], [], marker="o", ls="", mfc=C_BASE, mec=C_BASE, ms=2.5),
         plt.Line2D([], [], marker="o", ls="-", lw=0.6, mfc="white", mec=C_V8, color=C_V8, ms=3)]
    fig.legend(h, [f"DoR (median {med_v:.3f})", f"Simpler score (median {med_b:.3f})",
                   "* DoR, unreliable test (caveat)"],
               loc="upper left", bbox_to_anchor=(0.005, 0.965), fontsize=6, handlelength=1.6, labelspacing=0.3,
               borderaxespad=0, handletextpad=0.5)
    fig.text(0.005, 0.995, "a", fontsize=8, fontweight="bold", ha="left", va="top", color=INK)

    # b ------------------------------------------------------------------
    # 2026-11-28 (user): HCAS-style comparison and 2025 M dropped; panel c removed, b enlarged. FIG7_PANEL_C=1 restores
    keep_c = os.environ.get("FIG7_PANEL_C") == "1"
    ax = fig.add_axes([0.665, 0.60, 0.31, 0.30] if keep_c else [0.63, 0.16, 0.345, 0.74])
    e = pd.read_parquet(lib.HERE / "results" / "expert_years_scores.parquet")
    e = e[(e.set == "test") & (e.year == 2022)]
    order = ["intact", "moderate", "severe", "transformed"]
    rng = np.random.default_rng(0)
    vals = [e.loc[e.consensus == c, "dor"].to_numpy() for c in order]
    for i, (c, v) in enumerate(zip(order, vals)):          # raw points behind the boxes (user, 2026-10-25)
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
    ex = json.loads((lib.HERE / "results" / "expert_years.json").read_text())["2022"]["test"]
    ax.text(0.99, 0.98, f"M = {ex['J']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
    fig.text(0.545, 0.995, "b", fontsize=8, fontweight="bold", ha="left", va="top", color=INK)

    if not keep_c:
        pf.save(fig, "fig5_validation")
        print("median AUC", w.median().round(4).to_dict())
        return
    # c ------------------------------------------------------------------
    ax = fig.add_axes([0.745, 0.095, 0.23, 0.36])
    rk = json.loads((lib.HERE.parent / "national" / "data" / "aef" / "thicket" / "rank_rf_vs_v8.json").read_text())
    hc = json.loads((lib.HERE / "results" / "hcas_2025.json").read_text())["scores"]
    ext = json.loads((lib.HERE / "results" / "expert_years.json").read_text())
    # option 3 (2026-11-06): random forest and map-sample rows removed; expert test points only
    rows = [("Expert test points", None, 0),
            ("HCAS-style (2025 only)", {2025: hc["hcas"]["expert_J_test"]}, 1),
            ("DoR", {yr: ext[str(yr)]["test"]["J"] for yr in (2022, 2025)}, 2)]
    for lab, v, yy in rows:
        yy = -yy
        if v is None:
            ax.text(-0.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6,
                    fontweight="bold", color=INK)
            continue
        ax.text(-0.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, color=INK2)
        if len(v) == 2:
            ax.plot([v[2022], v[2025]], [yy + 0.2, yy - 0.2], color=C_V8, lw=0.6, zorder=2)
        for yr, mk in ((2022, "o"), (2025, "s")):
            if yr in v:
                ax.scatter(v[yr], yy + (0.2 if yr == 2022 else -0.2), marker=mk, s=18, facecolor=C_V8 if yr == 2022 else "white", edgecolor=C_V8,
                           lw=0.8, zorder=3)
    ax.set_yticks([])
    ax.set_xlim(0.4, 0.95)
    ax.set_ylim(-2.7, 0.6)
    ax.axvline(0.5, color=MUTED, lw=0.4, ls=(0, (2, 2)))
    ax.text(0.505, 0.55, "chance", fontsize=6, color=INK2, va="top")
    ax.set_xlabel("Class ranking, M (0.5 = chance)")
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    hh = [plt.Line2D([], [], marker="o", ls="", mfc=C_V8, mec=C_V8, ms=4),
          plt.Line2D([], [], marker="s", ls="", mfc="white", mec=C_V8, ms=4)]
    ax.legend(hh, ["2022", "2025"], loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, fontsize=6,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
    fig.text(0.545, 0.47, "c", fontsize=8, fontweight="bold", ha="left", va="top", color=INK)
    pf.save(fig, "fig5_validation")
    print({r[0]: r[1] for r in rows if r[1]}, "median AUC", w.median().round(4).to_dict())


if __name__ == "__main__":
    main()
