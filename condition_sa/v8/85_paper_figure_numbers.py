"""Copies the paper figures to figures/paper/numbered/ under their manuscript numbers (user, 2026-11-28: the
evaluation section moved to the end of the Results, and the supplementary figures were renumbered S1-S12;
later that day Fig. S8, the spline invariance, was dropped and S9-S12 became S8-S11; 1 Dec 2026: regrouped
into Notes S1-S7, Tables S2-S4 of the old order dropped in favour of the figures, figures renumbered S1-S13;
later on 1 Dec the rescaling figure (old S4, figS1_calibration) was dropped and S5-S13 became S4-S12).

The drawing scripts keep their own output names; this table maps each output to its number in the manuscript.
Change only MAP when the order changes again. Run: pixi run python v8/85_paper_figure_numbers.py
"""
import shutil

import lib

SRC = lib.HERE / "figures" / "paper"
OUT = SRC / "numbered"

# manuscript number -> output name of the drawing script (without extension)
MAP = {
    "Fig1": "fig1a_workflow",                       # workflow (53_paper_workflow_v2.py)
    "Fig2": "fig1_extent",                          # extent (44_)
    "Fig3": "fig3_condition_2022",                  # condition map (44_)
    "Fig4": "fig2_trajectory",                      # trajectory groups (44_)
    "Fig5": "fig4_matrix_2022",                     # trajectory x condition (44_)
    "Fig6": "fig_example_sites",                    # example sites (60_)
    "Fig7": "fig5_validation",                      # DoR performance (45_)
    # 1 Dec 2026: supplement regrouped into Notes S1-S7 that follow the main text; figures numbered by first citation
    "FigS1": "figS_bioregions",                     # condition and AUC by bioregion (83_)            Note S1
    "FigS2": "figS7_matrix_caveat_bioregions_2022", # caveat bioregions (44_)                         Note S1
    "FigS3": "figS10_reference_selection",          # reference and contrast selection (77_)          Note S1
    "FigS4": "figS_expert_decomp",                  # parts of the DoR vs expert class (bo/expert_dist_decomp_fig.py) Note S4
    "FigS5": "figS_nested_cv",                      # nested CV diagram (doc widget screenshot)       Note S5
    "FigS6": "figS_expert_corr",                    # expert M vs search objectives (bo/expert_corr_fig.py) Note S5
    "FigS7": "figS_drivers",                        # covariate quintiles (63_)                       Note S6
    "FigS8": "figS_forest_covariates",              # odds ratios (83_)                               Note S6
    "FigS9": "figS_sensitivity",                    # sensitivity shares (83_)                        Note S7
    "FigS10": "figS3_niaps_term",                   # with and without the invaded pool (47_)         Note S7
    "FigS11": "figS6_matrix_scope_2022",            # bioregion-wide vs local references (44_)        Note S7
    "FigS12": "figS8_matrix_reference_2022",        # stable vs all untransformed references (44_)    Note S7
    # figS_spline_invariance (82_) was dropped from the paper on 28 Nov 2026
    # figS1_calibration (47_, rescaling spline) was dropped on 1 Dec 2026
}


def main():
    OUT.mkdir(exist_ok=True)
    for num, name in MAP.items():
        found = False
        for ext in (".png", ".pdf"):
            src = SRC / f"{name}{ext}"
            if src.exists():
                shutil.copy2(src, OUT / f"{num}{ext}")
                found = True
        print(f"{num:7s} <- {name}" + ("" if found else "   MISSING"))


if __name__ == "__main__":
    main()
