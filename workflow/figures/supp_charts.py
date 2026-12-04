"""Supplementary charts of Tables S1-S4: covariate odds ratios, sensitivity settings, per-bioregion results.

Reads the table cells (text as in the supplementary tables) from results/supp_chart_tables/table_S{1..4}.csv, written
by numbers/supp_tables_csv.py; re-export them after any rerun, before drawing the figures. The charts have their own
style settings (not main_figures.py), with the same condition colours.

Inputs: results/supp_chart_tables/table_S{1..4}.csv
Outputs: results/figures/figS_forest_covariates, figS_sensitivity, figS_bioregions (.png, .pdf)
Run: pixi run python workflow/figures/supp_charts.py
"""
import csv
import os

import paths
import re
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker

# Style settings
INK = "#1a1a1a"
SECONDARY = "#4a4945"
AXIS_COL = "#8f8c85"
GRID_COL = "#e6e5df"

COL_NEAR = "#01665E"
COL_INDET = "#D8D2C2"
COL_DEGR = "#A6611A"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": AXIS_COL,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_axes(ax, keep_left=True, keep_bottom=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(keep_left)
    ax.spines["bottom"].set_visible(keep_bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COL)
        ax.spines[side].set_linewidth(0.5)
    ax.tick_params(axis="both", color=AXIS_COL, labelcolor=INK, width=0.5)


def parse_est_ci(cell_str):
    """Parse strings like '0.86 (0.63–1.33)' or '0.982 (0.970–0.990)'."""
    s = (cell_str or "").strip()
    if not s:
        return None
    m = re.match(r"^([0-9.]+)\s*\(\s*([0-9.]+)\s*[\u2010-\u2015\u2212\-]\s*([0-9.]+)\s*\)$", s)
    if not m:
        raise ValueError(f"Cannot parse estimate/CI from: {cell_str!r}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def parse_shares(cell_str):
    """Parse strings like '6 / 12 / 81' into (6, 12, 81)."""
    s = (cell_str or "").strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split("/")]
    if len(parts) != 3:
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def draw_stacked_bars(ax, y_positions, shares_list, bar_height=0.64, ref_lines=()):
    """Draw horizontal 100% stacked bars in order: near-natural, indeterminate, severely degraded.
    Left boundary is placed at near-natural share `a`, right boundary at `100 - c`, so bars span
    0..100 and align directly with `a` and `100 - c` reference lines.
    Segment percentages are printed inside when the table percentage is >= 7%.
    """
    for y, (a, b, c) in zip(y_positions, shares_list):
        x0 = 0.0
        x1 = float(a)
        x2 = 100.0 - float(c)
        x3 = 100.0

        segments = [
            (x0, x1 - x0, a, COL_NEAR, "#ffffff"),
            (x1, x2 - x1, b, COL_INDET, INK),
            (x2, x3 - x2, c, COL_DEGR, "#ffffff"),
        ]
        for left, width, pct_val, fill_col, txt_col in segments:
            ax.barh(
                y,
                width,
                left=left,
                height=bar_height,
                color=fill_col,
                edgecolor="white",
                linewidth=0.35,
                zorder=2,
            )
            if pct_val >= 7:
                tx = left + width / 2.0
                # If a dashed vertical reference line passes right through the label center,
                # nudge the label slightly within the segment so the line doesn't bisect digits.
                for rx in ref_lines:
                    if abs(tx - rx) < 2.6 and width >= 14.0:
                        if (rx - left) < (left + width - rx):
                            tx = min(left + width - 4.8, rx + 3.4)
                        else:
                            tx = max(left + 4.8, rx - 3.4)
                ax.text(
                    tx,
                    y,
                    f"{pct_val}",
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=6.3,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground=fill_col)],
                    zorder=5,
                )


def condition_legend_handles():
    return [
        Patch(facecolor=COL_NEAR, edgecolor="none", label="Near-natural"),
        Patch(facecolor=COL_INDET, edgecolor="none", label="Indeterminate"),
        Patch(facecolor=COL_DEGR, edgecolor="none", label="Severely degraded"),
    ]


# ---------------------------------------------------------------------------
# FIGURE 1: fig_forest_covariates
# ---------------------------------------------------------------------------
def make_figure_1(out_dir):
    with open("table_S4.csv", "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # Sort biomes top to bottom by Near-natural share, highest first
    def near_share_num(r):
        return float(r["Near-natural share"].strip().rstrip("%"))

    rows.sort(key=near_share_num, reverse=True)

    covariates = [
        ("Natural land within 2 km", "Natural land (2 km)"),
        ("Rainfall", "Rainfall"),
        ("Temperature", "Temperature"),
        ("Fire frequency", "Fire frequency"),
        ("Slope", "Slope"),
    ]

    fig, axes = plt.subplots(
        1, 5, figsize=(7.2, 3.3), sharey=True,
        gridspec_kw={"wspace": 0.14, "left": 0.27, "right": 0.985, "top": 0.77, "bottom": 0.16}
    )

    y_labels = [f"{r['Biome']} (n = {r['Cells'].strip()})" for r in rows]
    y_idx = list(range(len(rows)))
    panel_letters = ["(a)", "(b)", "(c)", "(d)", "(e)"]

    for col_idx, (ax, (cov_col, cov_title), p_let) in enumerate(zip(axes, covariates, panel_letters)):
        style_axes(ax, keep_left=(col_idx == 0), keep_bottom=True)
        ax.set_xscale("log")
        ax.set_xlim(0.14, 4.6)

        # Horizontal light grid lines across rows
        for y in y_idx:
            ax.axhline(y, color=GRID_COL, linewidth=0.5, zorder=1)

        # Reference vertical dashed line at OR = 1
        ax.axvline(1.0, color=AXIS_COL, linestyle="--", linewidth=0.7, zorder=1)

        for y, r in zip(y_idx, rows):
            est, lo, hi = parse_est_ci(r[cov_col])
            if lo > 1.0:
                col = COL_NEAR
                mfc = COL_NEAR
                mec = COL_NEAR
                lw = 1.25
                ms = 4.2
                z = 4
            elif hi < 1.0:
                col = COL_DEGR
                mfc = COL_DEGR
                mec = COL_DEGR
                lw = 1.25
                ms = 4.2
                z = 4
            else:
                col = AXIS_COL
                mfc = "#ffffff"
                mec = AXIS_COL
                lw = 0.85
                ms = 4.0
                z = 3

            ax.plot([lo, hi], [y, y], color=col, linewidth=lw, solid_capstyle="round", zorder=z)
            ax.plot(
                est, y, marker="o", markersize=ms,
                markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=0.9,
                zorder=z + 1
            )

        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.get_xaxis().set_major_formatter(mticker.FixedFormatter(["0.25", "0.5", "1", "2", "4"]))
        ax.xaxis.set_minor_locator(mticker.NullLocator())

        # Panel letter top-left and covariate title
        ax.text(
            0.0, 1.13, p_let, transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", va="bottom", ha="left", color=INK
        )
        ax.text(
            0.0, 1.03, cov_title, transform=ax.transAxes,
            fontsize=6.6, fontweight="bold", va="bottom", ha="left", color=INK,
            linespacing=1.05
        )

        if col_idx == 0:
            ax.set_yticks(y_idx)
            ax.set_yticklabels(y_labels, fontsize=7.0, color=INK)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)

        if col_idx == 2:
            ax.set_xlabel(
                "Odds ratio of near-natural share per standard deviation (95% CI)",
                fontsize=7.0, color=INK, labelpad=6
            )

    axes[0].set_ylim(len(rows) - 0.5, -0.5)

    # Tiny key above panels
    key_handles = [
        Line2D([0], [0], color=COL_NEAR, lw=1.25, marker="o", markersize=4.2,
               markerfacecolor=COL_NEAR, markeredgecolor=COL_NEAR,
               label="Higher near-natural share"),
        Line2D([0], [0], color=COL_DEGR, lw=1.25, marker="o", markersize=4.2,
               markerfacecolor=COL_DEGR, markeredgecolor=COL_DEGR,
               label="Lower near-natural share"),
        Line2D([0], [0], color=AXIS_COL, lw=0.85, marker="o", markersize=4.0,
               markerfacecolor="#ffffff", markeredgecolor=AXIS_COL, markeredgewidth=0.9,
               label="Interval includes 1"),
    ]
    fig.legend(
        handles=key_handles,
        loc="upper center",
        bbox_to_anchor=(0.62, 0.985),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.5,
        fontsize=6.8,
    )

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"figS_forest_covariates.{ext}"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2: fig_sensitivity
# ---------------------------------------------------------------------------
def make_figure_2(out_dir):
    with open("table_S2.csv", "r", encoding="utf-8-sig", newline="") as f:
        s2_raw = list(csv.DictReader(f))
    with open("table_S3.csv", "r", encoding="utf-8-sig", newline="") as f:
        s3_raw = list(csv.DictReader(f))

    col_all = "All old fields: near-natural / indeterminate / severely degraded (%)"
    col_pos = "Positive-trend land (%)"

    # Map Table S2 settings to short labels in table order (Main analysis first)
    # rows of Fig. S9 as in the manuscript (28 Nov 2026: the invasion-flag, invaded-reference and +-0.01 threshold
    # rows were dropped); keys are prefixes of the table_S2.csv settings, matched in this order
    s2_label_map = [
        ("Main analysis", "Main analysis"),
        ("Trend test with autocorrelation correction", "Trend test, serial autocorrelation correction"),
        ("Hamed–Rao test with false-discovery-rate control", "Trend test, FDR control"),
        ("All untransformed points as reference", "All untransformed points as reference"),
        ("All untransformed points as reference, without", "All untransformed, no old-field buffer"),
        ("No old-field buffer", "No old-field buffer"),
        ("No invaded contrast pool", "No invaded contrast pool"),
        ("No adjacent-bioregion contrast pool", "No adjacent-bioregion pool"),
        ("Stability cut at the 1st percentile", "Stability threshold at 1st percentile"),
        ("Stability cut at the 2nd percentile", "Stability threshold at 2nd percentile"),
        ("Local references where available", "Local references where available"),
        ("Without the six bioregions", "Without the caveat bioregions"),
    ]

    main_s2_row = next(r for r in s2_raw if r["Setting"].strip() == "Main analysis")
    main_all_shares = parse_shares(main_s2_row[col_all])
    main_pos_shares = parse_shares(main_s2_row[col_pos])

    s2_labels = []
    s2_all_shares = []
    s2_pos_shares = []

    def norm_dash(s):
        return re.sub(r"[\u2010-\u2015\u2212\-]", "-", s.strip())

    for prefix, short_lbl in s2_label_map:
        row = next(r for r in s2_raw if norm_dash(r["Setting"]).startswith(norm_dash(prefix)))
        s2_labels.append(short_lbl)
        raw_all = row[col_all].strip()
        if raw_all.lower() == "same as main analysis":
            s2_all_shares.append(main_all_shares)
        else:
            s2_all_shares.append(parse_shares(raw_all))
        s2_pos_shares.append(parse_shares(row[col_pos]))

    # Order Table S3 rows top to bottom
    s3_order = [
        ("Lowest out-of-fold threshold", "Lowest out-of-fold threshold"),
        ("Highest out-of-fold threshold", "Highest out-of-fold threshold"),
        ("Threshold - 0.02", "Threshold \u2212 0.02"),
        ("Main analysis", "Main analysis"),
        ("Threshold + 0.02", "Threshold + 0.02"),
    ]

    s3_labels = []
    s3_all_shares = []
    s3_pos_shares = []

    for prefix, short_lbl in s3_order:
        row = next(
            r for r in s3_raw
            if norm_dash(r["Threshold"]).startswith(norm_dash(prefix))
        )
        s3_labels.append(short_lbl)
        s3_all_shares.append(parse_shares(row[col_all]))
        s3_pos_shares.append(parse_shares(row[col_pos]))

    fig = plt.figure(figsize=(7.2, 5.5))

    # Position panels manually so row heights are identical within columns (and across columns).
    # Left column has 12 rows; right column has 5 rows (the ±0.01 rows were dropped, 28 Nov 2026).
    left_x = 0.255
    left_w = 0.255
    right_x = 0.720
    right_w = 0.255

    row_unit_h = 0.34 / 12.0  # physical figure fraction per bar row
    h_12 = 12 * row_unit_h    # 0.34
    h_7 = 5 * row_unit_h      # 5 rows of Table S3

    top_row_top = 0.895
    bot_row_top = 0.435

    ax_tl = fig.add_axes([left_x, top_row_top - h_12, left_w, h_12])
    ax_bl = fig.add_axes([left_x, bot_row_top - h_12, left_w, h_12])
    ax_tr = fig.add_axes([right_x, top_row_top - h_7, right_w, h_7])
    ax_br = fig.add_axes([right_x, bot_row_top - h_7, right_w, h_7])

    panels = [
        (ax_tl, s2_labels, s2_all_shares, main_all_shares, "(a)", "All old fields", True),
        (ax_tr, s3_labels, s3_all_shares, main_all_shares, "(b)", "All old fields (thresholds)", False),
        (ax_bl, s2_labels, s2_pos_shares, main_pos_shares, "(c)", "Positive-trend land", True),
        (ax_br, s3_labels, s3_pos_shares, main_pos_shares, "(d)", "Positive-trend land (thresholds)", False),
    ]

    for ax, labels, shares, ref_shares, p_let, title, is_s2 in panels:
        n_rows = len(labels)
        y_pos = list(range(n_rows))
        style_axes(ax, keep_left=True, keep_bottom=True)

        ref_near = float(ref_shares[0])
        ref_non_degr = 100.0 - float(ref_shares[2])
        ref_lines = (ref_near, ref_non_degr)

        draw_stacked_bars(ax, y_pos, shares, bar_height=0.68, ref_lines=ref_lines)

        # Reference vertical dashed lines at main-analysis near-natural and 100 - severely degraded
        for rx in ref_lines:
            ax.axvline(rx, color=INK, linestyle="--", linewidth=0.75, zorder=3)

        if is_s2:
            # Thin separator line under "Main analysis" (row 0)
            ax.axhline(0.5, color=AXIS_COL, linewidth=0.6, zorder=4)

        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=6.8, color=INK)

        # Bold "Main analysis" tick label
        for tick_lbl in ax.get_yticklabels():
            if tick_lbl.get_text() == "Main analysis":
                tick_lbl.set_fontweight("bold")

        ax.set_xlabel("Share of area (%)", fontsize=6.8, color=INK, labelpad=2.5)

        # Panel letter and title
        ax.text(
            0.0, 1.0, p_let,
            transform=ax.transAxes + mpl.transforms.ScaledTranslation(0, 4.5 / 72, fig.dpi_scale_trans),
            fontsize=8.0, fontweight="bold", va="bottom", ha="left", color=INK
        )
        ax.text(
            0.12, 1.0, title,
            transform=ax.transAxes + mpl.transforms.ScaledTranslation(0, 4.5 / 72, fig.dpi_scale_trans),
            fontsize=7.0, fontweight="bold", va="bottom", ha="left", color=INK
        )

    # Legend placed once above the first panel
    fig.legend(
        handles=condition_legend_handles(),
        loc="upper left",
        bbox_to_anchor=(left_x, 0.985),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.4,
        fontsize=7.0,
    )

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"figS_sensitivity.{ext}"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 3: fig_bioregions
# ---------------------------------------------------------------------------
def make_figure_3(out_dir):
    with open("table_S1.csv", "r", encoding="utf-8-sig", newline="") as f:
        s1_raw = list(csv.DictReader(f))

    col_shares = "Near-natural / indeterminate / severely degraded (%)"
    biome_order = [
        "Albany Thicket",
        "Azonal",
        "Forest",
        "Fynbos",
        "Grassland",
        "Indian Ocean Coastal Belt",
        "Nama-Karoo",
        "Savanna",
        "Succulent Karoo",
    ]

    # Filter rows that hold three numbers
    valid_rows = []
    for r in s1_raw:
        sh = parse_shares(r[col_shares])
        if sh is not None:
            r["_shares"] = sh
            valid_rows.append(r)

    # Build vertical layout with group header slots and bioregion slots
    layout_items = []
    cur_y = 0.0
    for b_idx, biome in enumerate(biome_order):
        b_rows = [r for r in valid_rows if r["Biome"].strip() == biome]
        if not b_rows:
            continue
        # Sort by severely degraded share, largest first (tie-break by near-natural ascending)
        b_rows.sort(key=lambda r: (-r["_shares"][2], r["_shares"][0], r["Bioregion"]))

        if b_idx > 0:
            cur_y += 0.35
        layout_items.append({"type": "header", "y": cur_y, "biome": biome})
        cur_y += 0.9
        for r in b_rows:
            name = r["Bioregion"].strip()
            if name.endswith(" / Sub-Escarpment Savanna"):
                name = name[: -len(" / Sub-Escarpment Savanna")]
            is_caveat = r["Status"].strip().startswith("Caveat")
            if is_caveat:
                name = f"{name}*"

            scored_val = float(r["Scored (kha)"].strip())
            scored_str = f"{scored_val:.1f}" if scored_val < 10.0 else f"{int(round(scored_val))}"
            auc_parsed = parse_est_ci(r["AUC (95% CI)"])

            layout_items.append({
                "type": "row",
                "y": cur_y,
                "name": name,
                "shares": r["_shares"],
                "scored_str": scored_str,
                "auc": auc_parsed,
                "is_caveat": is_caveat,
            })
            cur_y += 1.0

    fig = plt.figure(figsize=(7.2, 8.5))
    ax_bars = fig.add_axes([0.285, 0.055, 0.385, 0.875])
    ax_auc = fig.add_axes([0.755, 0.055, 0.215, 0.875], sharey=ax_bars)

    style_axes(ax_bars, keep_left=False, keep_bottom=True)
    style_axes(ax_auc, keep_left=True, keep_bottom=True)

    row_items = [it for it in layout_items if it["type"] == "row"]
    header_items = [it for it in layout_items if it["type"] == "header"]

    # Draw stacked bars
    draw_stacked_bars(
        ax_bars,
        [it["y"] for it in row_items],
        [it["shares"] for it in row_items],
        bar_height=0.72,
    )

    # Bioregion y-tick labels
    ax_bars.set_yticks([it["y"] for it in row_items])
    ax_bars.set_yticklabels([it["name"] for it in row_items], fontsize=6.8, color=INK)
    ax_bars.tick_params(axis="y", length=0, pad=4)

    # Biome group headers and scored (kha) text column
    for h_it in header_items:
        hy = h_it["y"]
        ax_bars.text(
            -2.0, hy, h_it["biome"],
            ha="right", va="center",
            fontsize=7.2, fontweight="bold", color=INK,
            clip_on=False,
        )
        ax_bars.plot([0, 100], [hy, hy], color=GRID_COL, linewidth=0.6, zorder=1)
        ax_auc.plot([0.65, 1.008], [hy, hy], color=GRID_COL, linewidth=0.6, zorder=1)

    for it in row_items:
        y = it["y"]
        ax_bars.text(
            114.5, y, it["scored_str"],
            ha="right", va="center",
            fontsize=6.6, color=SECONDARY,
            clip_on=False,
        )
        ax_auc.axhline(y, color=GRID_COL, linewidth=0.45, zorder=1)

        if it["auc"] is not None:
            est, lo, hi = it["auc"]
            lo_clip = max(0.65, lo)
            hi_clip = min(1.008, hi)
            ax_auc.plot(
                [lo_clip, hi_clip], [y, y],
                color=INK, linewidth=1.0, solid_capstyle="round", zorder=3,
                clip_on=False,
            )
            mfc = "#ffffff" if it["is_caveat"] else INK
            ax_auc.plot(
                est, y, marker="o", markersize=4.0,
                markerfacecolor=mfc, markeredgecolor=INK, markeredgewidth=0.9,
                zorder=4, clip_on=False,
            )

    # Reference line at AUC = 0.9
    ax_auc.axvline(0.9, color=AXIS_COL, linestyle="--", linewidth=0.7, zorder=2)

    ax_bars.set_xlim(0, 100)
    ax_bars.set_xticks([0, 20, 40, 60, 80, 100])
    ax_bars.set_xlabel("Share of assessed old-field area (%)", fontsize=7.0, color=INK, labelpad=5)

    ax_auc.set_xlim(0.65, 1.008)
    ax_auc.set_xticks([0.70, 0.80, 0.90, 1.00])
    ax_auc.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax_auc.tick_params(axis="y", left=False, labelleft=False)
    ax_auc.set_xlabel("Out-of-fold AUC (95% CI)", fontsize=7.0, color=INK, labelpad=5)

    max_y = layout_items[-1]["y"] + 0.65
    min_y = layout_items[0]["y"] - 0.65
    ax_bars.set_ylim(max_y, min_y)

    # Panel letters (a) and (b) and Scored (kha) column header aligned above the panels
    ax_bars.text(
        0.0, 1.012, "(a)", transform=ax_bars.transAxes,
        fontsize=8.0, fontweight="bold", va="bottom", ha="left", color=INK
    )
    ax_bars.text(
        1.145, 1.008, "Assessed area\n(kha)", transform=ax_bars.transAxes,
        ha="right", va="bottom",
        fontsize=6.6, fontweight="bold", color=SECONDARY,
        linespacing=1.05, clip_on=False,
    )
    ax_auc.text(
        0.0, 1.012, "(b)", transform=ax_auc.transAxes,
        fontsize=8.0, fontweight="bold", va="bottom", ha="left", color=INK
    )

    # Condition legend placed once above the first panel
    fig.legend(
        handles=condition_legend_handles(),
        loc="upper left",
        bbox_to_anchor=(0.28, 0.988),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.3,
        fontsize=7.0,
    )

    # Marker key above the AUC panel
    auc_handles = [
        Line2D([0], [0], color=INK, lw=1.0, marker="o", markersize=4.0,
               markerfacecolor=INK, markeredgecolor=INK, label="Reported"),
        Line2D([0], [0], color=INK, lw=1.0, marker="o", markersize=4.0,
               markerfacecolor="#ffffff", markeredgecolor=INK, markeredgewidth=0.9,
               label="Caveat (*)"),
    ]
    fig.legend(
        handles=auc_handles,
        loc="upper left",
        bbox_to_anchor=(0.75, 0.988),
        ncol=2,
        frameon=False,
        handlelength=1.3,
        handletextpad=0.4,
        columnspacing=1.0,
        fontsize=6.8,
    )

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"figS_bioregions.{ext}"), dpi=300)
    plt.close(fig)


def main():
    out_dir = str(paths.FIGURES)
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(paths.RESULTS / "supp_chart_tables")     # table_S1..S4.csv
    make_figure_1(out_dir)
    make_figure_2(out_dir)
    make_figure_3(out_dir)


if __name__ == "__main__":
    main()
