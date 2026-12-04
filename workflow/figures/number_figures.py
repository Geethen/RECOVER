"""Copies the figures to results/figures/article/ under their numbers in the article (Fig1 ... FigS12).

The drawing scripts keep their own output names; MAP below gives the article number of each output. Fig. S5 (the
nested cross-validation diagram) is drawn by hand and kept in docs/figures/. Run this script last, after the other
figure scripts (it is the last step of `pixi run figures`). A figure that is missing is reported, not an error,
because the example sites (Fig. 6) need Earth Engine imagery and Figs S4 and 7b need the non-public expert points.

Inputs: results/figures/*.png, *.pdf; docs/figures/figS5_nested_cv.png
Outputs: results/figures/article/Fig<n>.{png,pdf}
Run: pixi run python workflow/figures/number_figures.py
"""
import shutil

import paths

SRC = paths.FIGURES
OUT = SRC / "article"

# article number -> output name of the drawing script (without extension), and the script that draws it
MAP = {
    "Fig1": "fig1a_workflow",                       # figures/fig_workflow.py: workflow
    "Fig2": "fig1_extent",                          # figures/main_figures.py: old-field extent
    "Fig3": "fig3_condition_2022",                  # figures/main_figures.py: condition map and biome bars
    "Fig4": "fig2_trajectory",                      # figures/main_figures.py: trajectory groups
    "Fig5": "fig4_matrix_2022",                     # figures/main_figures.py: trajectory x condition
    "Fig6": "fig_example_sites",                    # figures/fig_example_sites.py: example sites
    "Fig7": "fig5_validation",                      # figures/fig_validation.py: DoR performance
    "FigS1": "figS_bioregions",                     # figures/supp_charts.py: condition and AUC by bioregion
    "FigS2": "figS7_matrix_caveat_bioregions_2022", # figures/main_figures.py: caveat bioregions
    "FigS3": "figS10_reference_selection",          # figures/fig_reference_selection.py: reference selection
    "FigS4": "figS_expert_decomp",                  # figures/fig_expert_decomposition.py: parts of the DoR
    "FigS5": "figS5_nested_cv",                     # docs/figures/ (hand-drawn diagram)
    "FigS6": "figS_expert_corr",                    # figures/fig_expert_correlation.py: expert M vs objectives
    "FigS7": "figS_drivers",                        # numbers/drivers.py: covariate quintiles
    "FigS8": "figS_forest_covariates",              # figures/supp_charts.py: odds ratios
    "FigS9": "figS_sensitivity",                    # figures/supp_charts.py: sensitivity shares
    "FigS10": "figS3_niaps_term",                   # figures/supp_figures.py: with and without the invaded pool
    "FigS11": "figS6_matrix_scope_2022",            # figures/main_figures.py: bioregion-wide vs local references
    "FigS12": "figS8_matrix_reference_2022",        # figures/main_figures.py: stable vs all untransformed references
}
STATIC = paths.ROOT / "docs" / "figures"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    for num, name in MAP.items():
        found = False
        for ext in (".png", ".pdf"):
            for src in (SRC / f"{name}{ext}", STATIC / f"{name}{ext}"):
                if src.exists():
                    shutil.copy2(src, OUT / f"{num}{ext}")
                    found = True
                    break
        print(f"{num:7s} <- {name}" + ("" if found else "   MISSING"))
        if not found:
            missing.append(num)
    print(f"{len(MAP) - len(missing)} of {len(MAP)} figures in {OUT}" + (f"; missing: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
