"""Main figures of the article (extent, trajectory, condition, trajectory x condition) and the shared plot style.

This module is also the plot-style library of the other figure scripts: they load it with
paths.load_script("figures/main_figures.py") and use its colours (INK, C_GOOD, C_IND, C_POOR, C_GROUP, EARTH, ...),
page size (MM), save() (PDF + 600 dpi PNG into results/figures/), base map (basemap, draw_base, grid, mapcbar) and
bar helpers (hbars, cond_legend).

Journal style: 183 mm wide, Arial, bold lowercase panel letters, no titles inside panels, text >= 6 pt (5.5 pt only
for numbers inside bars). Files written to results/figures/ (.pdf and .png):

  fig1_extent        old-field density map (10 km cells, earthy log ramp, numbered bioregions) and nested
                     area bars per biome; the key to the bioregion numbers goes to fig1_extent_bioregion_key.txt
  fig2_trajectory    vegetation trajectory groups (2000-2022): map of the positive-trend share, and group shares
                     per biome with a bold "positive trend" total
  fig3_condition_YYYY  condition: ternary map of the three class shares per cell (Schoeley 2021,
                     CIELAB mix of the three class colours, k = 4) and class shares per biome; alternatives:
                     _alt_dominant (dominant class x strength), _alt_small_multiples, _alt_bivariate
  fig4_matrix_YYYY   trajectory x condition (stable references); the same code draws the supplementary matrices
                     figS6_matrix_scope (scope comparison), figS7_matrix_caveat_bioregions (unreported and caveat
                     bioregions) and figS8_matrix_reference (reference pool)

Maps: exact 10 km cells (no stretching), smoothed biome lines, unreported bioregions hatched in grey, scale
bar, north arrow and colour key grouped in the south-east ocean, share maps need >= 50 ha of scored old field per
cell. Colours: condition = teal / warm grey / brown; trajectory = blues for the positive-trend groups, plum
invaded candidate, grey no trend, red declining (never the condition teal or brown); old-field density = purples.
Text on colour fills is white or near-black by contrast. Biome order is fixed (BIOME_ORDER) across the biome panels.

Condition = the REPORTED class, scope scorer.REPORT_SCOPE: the bioregion class (cls_bio); with env
DOR_REPORT_SCOPE=hyb, the hybrid class (local where the pixel has a ring, else bioregion;
numbers/headline_numbers.py). Column cls_rep_<year> holds it; the hybrid is a sensitivity analysis.
Population as in numbers/trend_condition_matrix.py (still natural in SANLC 2022, trajectory class, reported
bioregions); the extent figure uses every old-field pixel. Presentation only: no analysis number changes.

Inputs: outputs of numbers/trend_condition_matrix.py, data/extracted/aef/abandoned/points.parquet,
        results/headline_numbers.json, results/oldfield_scores_allnat/, data/external/bioregions_30m.tif
Outputs: results/figures/fig1_extent, fig2_trajectory, fig3_condition_<year>*, fig4_matrix_<year>, figS6-S8 matrices
Run: pixi run python workflow/figures/main_figures.py
     (env FIG_DPI=150 for a quick PNG; FIGS=2,3 renders only those figures)
"""
import glob
import json
import os

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

import paths
import scorer
import shared

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

pc = paths.load_script("numbers/matrix_checks.py", "pc")
pm = pc.pm

OUT = paths.FIGURES
OUT.mkdir(parents=True, exist_ok=True)
DPI = int(os.environ.get("FIG_DPI", 600))
MM = 1 / 25.4
INK, INK2, MUTED, GRID, LAND = "#1a1a1a", "#4a4945", "#8f8c85", "#e6e5df", "#f2f0eb"
# condition classes (near-natural / indeterminate / severely degraded): teal -> warm grey -> brown (the ends of
# the BrBG scheme; the pair keeps a lightness gap so that it stays apart under deutan/protan simulation) and light
# tints for the dominant map. The bluish teal #01665E stays further from the brown #A6611A in the ternary mixes and
# under deutan/protan than a green would.
C_GOOD, C_IND, C_POOR = "#01665E", "#D8D2C2", "#A6611A"
TINT = {"good": ("#80CDC1", C_GOOD), "indistinguishable": ("#DEDAD0", "#858279"), "poor": ("#DDB98F", C_POOR)}
CLASSES = ("good", "indistinguishable", "poor")
CLASS_NAME = {"good": "Near-natural", "indistinguishable": "Indeterminate", "poor": "Severely degraded"}
# trajectory groups (blues = positive trend; deliberately not the condition green or brown)
C_GROUP = {"both up": "#08519C", "GPP only": "#4292C6", "height only": "#9ECAE1", "invaded candidate": "#9E3A84",
           "stable": "#DAD9D3", "degrading": "#C8443A"}
LABEL = {"both up": "GPP and height up", "GPP only": "GPP up only", "height only": "Height up only",
         "invaded candidate": "Invaded candidate", "stable": "No significant trend", "degrading": "Declining"}
POSITIVE = ("both up", "GPP only", "height only")
C_POS = "#08519C"
# old-field density map: purple sequential ramp (brown is reserved for severely degraded); nested bars take its steps
EARTH = ["#EFEDF5", "#BCBDDC", "#9E9AC8", "#6A51A3", "#3F007D"]
EARTHY = LinearSegmentedColormap.from_list("earth", EARTH)
C_NEST = ("#E7E5EF", "#BCBDDC", "#6A51A3")
C_BAR = ("#D4D4D4", "#525252")      # extent figure, panel b: neutral greys, not the purple of the density map
GREENS = LinearSegmentedColormap.from_list("g", ["#DEEBF7", "#9ECAE1", "#4292C6", "#08519C", "#08306B"])  # trajectory map
BLUES = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])  # supp. figures
# fixed biome order = descending scored area (biome bar panels)
BIOME_ORDER = ["Savanna", "Grassland", "Fynbos", "Succulent Karoo", "Nama-Karoo", "Albany Thicket",
               "Indian Ocean Coastal Belt", "Azonal"]
WRAP = {"Indian Ocean Coastal Belt": "Indian Ocean\nCoastal Belt"}
ALT_END = {"good": C_GOOD, "indistinguishable": "#77756E", "poor": C_POOR}     # end of the share ramps (alt maps)
C_SKIP, C_SKIP_HATCH = "#E4E2DC", "#C9C6BE"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.linewidth": 0.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "hatch.linewidth": 0.3})
CELL = 10_000.0
MIN_HA = 50.0      # share maps: at least 50 ha of scored old field per 10 km cell
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]


def lum(col):
    """WCAG relative luminance of a colour."""
    c = np.array(to_rgb(col))
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(c @ [0.2126, 0.7152, 0.0722])


def text_on(col, dark=INK):
    """White or near-black text, whichever has the higher contrast on `col`."""
    cw = 1.05 / (lum(col) + 0.05)
    cd = (lum(col) + 0.05) / (lum(dark) + 0.05)
    return "white" if cw >= cd else dark


def letter(ax, s, x=-0.02, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right", color=INK)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- base map
_MAPX = {}


def _lesotho(R, tf):
    """Lesotho mask on the 1 km grid. The bioregion raster covers Lesotho (mostly as bioregion 11), but it is a
    separate country: no SA outline is available, so it is the Natural Earth polygon (110 m, shipped with pyogrio's
    test fixtures) projected to the raster CRS, rounded (+/- 8 km buffer) and rasterised. All False if unavailable."""
    try:
        from pathlib import Path

        import geopandas as gpd
        import pyogrio
        import rasterio
        from rasterio import features
        from rasterio.transform import Affine
        shp = Path(pyogrio.__file__).parent / "tests" / "fixtures" / "naturalearth_lowres" / "naturalearth_lowres.shp"
        g = gpd.read_file(shp)
        g = g[g[[c for c in g.columns if c.lower() in ("name", "admin")][0]] == "Lesotho"]
        with rasterio.open(paths.EXTERNAL / "bioregions_30m.tif") as r:
            crs = r.crs
        geom = g.to_crs(crs).geometry.iloc[0].buffer(8000).buffer(-8000).buffer(1500)
        return features.rasterize([(geom, 1)], out_shape=R.shape, transform=Affine(*tf[:6]), dtype="uint8").astype(bool)
    except Exception as e:      # noqa: BLE001
        print("Lesotho mask unavailable:", e)
        return np.zeros(R.shape, bool)


def basemap():
    """land mask (1 km), biome codes, extent; the smoothed line work is built once in `_mapx`."""
    z = np.load(paths.POINTS / "bioregion_core_1km.npz")
    R, tf = z["R"], z["tf"]
    les = _lesotho(R, tf)
    _MAPX["les"] = les
    _MAPX["landfull"] = R > 0
    R = np.where(les, 0, R)                     # Lesotho is not part of the mapped land
    code = {"Fynbos": 1, "Succulent Karoo": 2, "Nama-Karoo": 3, "Savanna": 4, "Grassland": 5, "Albany Thicket": 6,
            "Indian Ocean Coastal Belt": 7, "Desert": 8, "Forest": 9, "Azonal": 0}
    lut = np.full(int(R.max()) + 1, -1)
    for b in np.unique(R):
        if b:
            lut[b] = code.get(pc.BIOME.get(int(b), "Azonal"), 0)
    B = lut[R]
    # azonal strips / inclusions take the nearest zonal biome, so only biome boundaries are drawn
    from scipy import ndimage
    _, (ii, jj) = ndimage.distance_transform_edt(B <= 0, return_indices=True)
    B = np.where(R > 0, B[ii, jj], -1)
    x0, y0 = tf[2], tf[5]
    ext = (x0, x0 + tf[0] * R.shape[1], y0 + tf[4] * R.shape[0], y0)
    _MAPX["R"] = R
    _MAPX["tf"] = tf
    return R > 0, B, ext


def _lines(field, xs, ys):
    import contourpy
    gen = contourpy.contour_generator(xs, ys, field)
    return gen.lines(0.5)


def _interior_point(mask, xs, ys):
    """Point of maximum distance to the edge inside the largest connected part of `mask`."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    big = lab == (1 + np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    dt = ndimage.distance_transform_edt(np.pad(big, 1))[1:-1, 1:-1]
    r, c = np.unravel_index(np.argmax(dt), dt.shape)
    return xs[c], ys[r]


def _mapx(land, B, ext):
    """Smoothed boundaries (built once): biome and bioregion lines, coast, gated fill, label anchors."""
    key = (id(B), B.shape)
    if _MAPX.get("key") == key:
        return _MAPX
    from scipy import ndimage
    R = _MAPX["R"]
    H, W = R.shape
    dx, dy = (ext[1] - ext[0]) / W, (ext[3] - ext[2]) / H
    xs = ext[0] + (np.arange(W) + 0.5) * dx
    ys = ext[3] - (np.arange(H) + 0.5) * dy
    sg = 3.0                                    # smoothing of the interior boundary lines (1 km cells)
    ls = ndimage.gaussian_filter(land.astype(float), sg)
    les = _MAPX["les"]
    out = {"key": key, "R": R, "xs": xs, "ys": ys, "ls": ls}
    pad = 6
    xsp = np.r_[xs[0] - dx * np.arange(pad, 0, -1), xs, xs[-1] + dx * np.arange(1, pad + 1)]
    ysp = np.r_[ys[0] + dy * np.arange(pad, 0, -1), ys, ys[-1] - dy * np.arange(1, pad + 1)]
    P = lambda a: np.pad(a, pad)  # noqa: E731
    full = _MAPX["landfull"].astype(float)     # national outline includes Lesotho, drawn separately below
    out["coast"] = _lines(P(ndimage.gaussian_filter(full, 1.2)), xsp, ysp)
    out["les_line"] = _lines(P(ndimage.gaussian_filter(les.astype(float), 1.2)), xsp, ysp) if les.any() else []
    out["landfield"] = (P(ndimage.gaussian_filter(land.astype(float), 1.2)), xsp, ysp)
    ratio = lambda m: np.where(ls > 0.05, ndimage.gaussian_filter(m.astype(float), sg) / np.maximum(ls, 0.05), 0.0)  # noqa: E731
    out["biome"] = [seg for v in range(1, 10) if (B == v).any() for seg in _lines(P(ratio(B == v)), xsp, ysp)]
    out["bio"] = [seg for b in np.unique(R) if b for seg in _lines(P(ratio(R == b)), xsp, ysp)]
    out["dx"], out["dy"] = dx, dy
    # unreported = scorer.SKIP plus bioregions with no bioregion threshold (e.g. Sub-Escarpment Savanna, < 35 stable
    # references); headline_numbers.json "skip" holds both, so the hatch matches the biome bars
    _skip = set(pm.scorer.SKIP) | set(json.loads((paths.RESULTS / "headline_numbers.json").read_text()).get("skip", []))
    gated = np.isin(R, list(_skip))
    out["gated"] = (P(ndimage.gaussian_filter(gated.astype(float), 1.2)), xsp, ysp)
    # outline only around parts >= 300 km2 (small fragments drew dark specks)
    _lab, _n = ndimage.label(gated)
    _sz = ndimage.sum(gated, _lab, range(1, _n + 1)) if _n else np.array([])
    _big = np.isin(_lab, 1 + np.flatnonzero(_sz >= 300))
    _hl, _hn = ndimage.label(~_big)                   # fill holes < 300 km2 as well (specks inside the outline)
    _hs = ndimage.sum(~_big, _hl, range(1, _hn + 1)) if _hn else np.array([])
    _big |= np.isin(_hl, 1 + np.flatnonzero(_hs < 300))
    out["gated_outline"] = (P(ndimage.gaussian_filter(_big.astype(float), 2.0)), xsp, ysp)
    out["lesotho"] = _interior_point(les, xs, ys) if les.any() else None
    out["biome_pts"] = {nm: _interior_point(B == c, xs, ys) for nm, c in
                        (("Savanna", 4), ("Grassland", 5), ("Nama-Karoo", 3), ("Succulent Karoo", 2), ("Fynbos", 1))}
    _MAPX.update(out)
    return _MAPX


def draw_base(ax, land, B, ext, south=0.16, block_mm=16.8, anchor="W", furniture=True, scale=True, hatch=True,
              bio_lines=False, lesotho_label=True, pad_right=30_000, scale_pos=None):
    """Land, hatched unreported bioregions, smoothed biome lines and coast, scale bar and north arrow in the ocean.
    `south`: extra ocean (fraction of the map height) below the land for the furniture; `block_mm`: height of the
    key (colour bar or swatch matrix) that sits under the scale bar."""
    m = _mapx(land, B, ext)
    f, xs, ys = m["landfield"]
    ax.contourf(xs, ys, f, levels=[0.5, 2], colors=[LAND], zorder=0)
    f, xs, ys = m["gated"]
    cs = ax.contourf(xs, ys, f, levels=[0.5, 2], colors=[C_SKIP], hatches=["//////"], zorder=1)
    cs.set_edgecolor(C_SKIP_HATCH)
    cs.set_linewidth(0.0)
    # hatch lines again above the data layer (zorder 2), so an unreported bioregion stays visible where a map draws
    # every old field (extent density map)
    cs2 = ax.contourf(xs, ys, f, levels=[0.5, 2], colors="none", hatches=["//////"], zorder=2.5)
    cs2.set_edgecolor("white")                       # dark grey hatch vanished on dark purple
    cs2.set_linewidth(0.0)
    fo, xo, yo = m["gated_outline"]
    ax.contour(xo, yo, fo, levels=[0.5], colors="#5E5B55", linewidths=0.45, zorder=2.6)   # outline of the unreported area
    if bio_lines:
        # pale grey bioregion lines vanish under the density cells. Cased lines (white under dark grey)
        # stay visible on light land and on dark purple; biome lines are the same, thicker.
        # small closed loops (azonal inclusions, < 25 km of line) are left out so that the line work stays readable
        def _long(segs, km=25):
            return [s for s in segs if len(s) > 1 and np.hypot(*np.diff(s, axis=0).T).sum() >= km * 1000]
        bio, biome = _long(m["bio"], 40), _long(m["biome"], 120)
        ax.add_collection(LineCollection(bio, colors="white", linewidths=0.9, alpha=0.8, zorder=3))
        ax.add_collection(LineCollection(bio, colors="#4A4743", linewidths=0.4, zorder=3.05))
        ax.add_collection(LineCollection(biome, colors="white", linewidths=1.2, alpha=0.8, zorder=3.1))
        ax.add_collection(LineCollection(biome, colors="#1F1E1C", linewidths=0.6, zorder=3.2))
    else:
        ax.add_collection(LineCollection(m["biome"], colors="#B8B5AD", linewidths=0.3, zorder=3.2))
    ax.add_collection(LineCollection(m["les_line"], colors="#9E9B93", linewidths=0.4, zorder=3.3))
    ax.add_collection(LineCollection(m["coast"], colors=INK2, linewidths=0.5, zorder=3.4))
    if m["lesotho"] is not None and lesotho_label:
        ax.text(*m["lesotho"], "Lesotho", fontsize=6, style="italic", color=MUTED, ha="center", va="center",
                zorder=5, path_effects=HALO)
    ax.set_aspect("equal")
    ax.set_anchor(anchor)
    ax.axis("off")
    pad = 30_000
    ax.set_xlim(ext[0] - 2 * pad, ext[1] + pad_right)
    ax.set_ylim(ext[2] - south * (ext[3] - ext[2]), ext[3] + pad)
    if furniture:
        _furniture(ax, block_mm, scale, hatch, scale_pos)


def _units(ax):
    """metres per mm on the printed map, plus the lower-right corner of the axes in data units."""
    ax.apply_aspect()
    fw = ax.figure.get_size_inches()[0] * 25.4
    x0, x1 = ax.get_xlim()
    return (x1 - x0) / (ax.get_position().width * fw), x1, ax.get_ylim()[0]


def _furniture(ax, block_mm, scale=True, hatch=True, scale_pos=None):
    """Furniture in the south-east ocean, bottom to top: key to the hatched bioregions, the colour key (drawn by
    mapcbar / swatch_matrix, `block_mm` high), then scale bar and north arrow on one row."""
    u, xr, yb = _units(ax)
    X = lambda mm: xr - mm * u  # noqa: E731
    Y = lambda mm: yb + mm * u  # noqa: E731
    if hatch:
        hx, hy = X(34), Y(1.8)
        ax.add_patch(Rectangle((hx, hy), 3.0 * u, 2.0 * u, fc=C_SKIP, ec=C_SKIP_HATCH, hatch="//////", lw=0.0, zorder=6))
        ax.text(hx + 3.8 * u, hy + 1.0 * u, "Not reported in this study", fontsize=6, ha="left", va="center",
                color=INK2, zorder=6)
    if not scale:
        return
    y = block_mm + 2.0
    L = 200_000 / u                          # 200 km in mm
    x0 = xr - 23 * u                         # left end of the 0-200 km bar
    if scale_pos is not None:                # (mm from the right edge, mm above the bottom): bar and arrow side by side
        x0, y = xr - scale_pos[0] * u, scale_pos[1]
    ax.add_patch(Rectangle((x0, Y(y)), 100_000, 0.9 * u, fc="black", ec="black", lw=0.4, zorder=6))
    ax.add_patch(Rectangle((x0 + 100_000, Y(y)), 100_000, 0.9 * u, fc="white", ec="black", lw=0.4, zorder=6))
    for k, t in ((0, "0"), (100_000, "100"), (200_000, "200 km")):
        ax.text(x0 + k, Y(y + 1.3), t, fontsize=6, ha="center" if k < 200_000 else "left", va="bottom",
                color=INK, zorder=6)
    # north arrow: slim triangle with N
    cx, ya = X(5.0), Y(y + 3.6)
    if scale_pos is not None:
        cx, ya = x0 + (L + 11.0) * u, Y(y - 0.4)
    ax.add_patch(Polygon([(cx, ya + 5.0 * u), (cx - 1.3 * u, ya), (cx + 1.3 * u, ya)], fc=INK, ec="none", zorder=6))
    ax.text(cx, ya + 5.5 * u, "N", fontsize=6, fontweight="bold", ha="center", va="bottom", color=INK, zorder=6)
    del L


def cell_ext(ext):
    """Extent of the 10 km grid returned by grid(): exactly nx*CELL by ny*CELL, anchored at the top-left."""
    nx, ny = int(np.ceil((ext[1] - ext[0]) / CELL)), int(np.ceil((ext[3] - ext[2]) / CELL))
    return ext[0], ext[0] + nx * CELL, ext[3] - ny * CELL, ext[3]


def grid(x, y, v, ext, how="sum", min_ha=MIN_HA):
    """10 km grid on exact cell edges (extent: cell_ext). how="mean": mean of v over the pixels in the cell, NaN
    where the cell holds less than `min_ha` of scored old field (30 m pixels, pm.HA each)."""
    ge = cell_ext(ext)
    nx, ny = int(round((ge[1] - ge[0]) / CELL)), int(round((ge[3] - ge[2]) / CELL))
    i = np.clip(((x - ge[0]) // CELL).astype(int), 0, nx - 1)
    j = np.clip(((ge[3] - y) // CELL).astype(int), 0, ny - 1)
    s = np.zeros((ny, nx))
    np.add.at(s, (j, i), v)
    if how == "mean":
        n = np.zeros((ny, nx))
        np.add.at(n, (j, i), 1)
        with np.errstate(invalid="ignore"):
            s = np.where(n * pm.HA >= min_ha, s / np.maximum(n, 1), np.nan)
    else:
        s[s == 0] = np.nan
    return s


def mapcbar(fig, ax, im, label, ticks=None, fmt=None, extend="neither", ticklabels=None):
    """Horizontal colour bar in the south-east ocean, label above it."""
    u, xr, yb = _units(ax)
    w, h = 31.0, 2.0
    cax = ax.inset_axes([xr - (3 + w) * u, yb + 7.9 * u, w * u, h * u], transform=ax.transData)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks, format=fmt, extend=extend)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=1.5, width=0.4, labelsize=6, pad=1)
    if ticklabels is not None:
        cb.ax.set_xticklabels(ticklabels)
    ax.text(xr - (3 + w) * u, yb + 10.7 * u, label, fontsize=6, ha="left", va="bottom", color=INK, linespacing=1.05)
    return cb


def swatch_matrix(ax, title):
    """3 x 2 key of the dominant-class map: rows = class, columns = largest share < 50 % / >= 50 %."""
    u, xr, yb = _units(ax)
    s, sh, g = 7.2, 3.0, 0.5             # swatch width, height and gap in mm
    wlab = 18.5
    x0 = xr - (3 + wlab + 2 * (s + g)) * u
    top = yb + (5.0 + 3 * (sh + g)) * u
    for r, c in enumerate(CLASSES):
        yy = top - (r + 1) * (sh + g) * u
        ax.text(x0 + (wlab - 1.0) * u, yy + sh / 2 * u, CLASS_NAME[c], fontsize=6, ha="right", va="center", color=INK)
        for k in range(2):
            ax.add_patch(Rectangle((x0 + (wlab + k * (s + g)) * u, yy), s * u, sh * u, fc=TINT[c][k], ec="none", zorder=6))
    for k, t in enumerate(("< 50%", "≥ 50%")):
        ax.text(x0 + (wlab + k * (s + g) + s / 2) * u, top + 0.2 * u, t, fontsize=6, ha="center", va="bottom", color=INK2)
    ax.text(x0 + (wlab + s + g / 2) * u, top + 3.0 * u, "Share of dominant class", fontsize=6, ha="center", va="bottom",
            color=INK2)
    ax.text(x0, top + 6.2 * u, title, fontsize=6, ha="left", va="bottom", color=INK, linespacing=1.05)


def fig_letters(fig, items):
    for s, x, y in items:
        fig.text(x, y, s, fontsize=8, fontweight="bold", va="top", ha="left", color=INK)


# ---------------------------------------------------------------- bars
def hbars(ax, rows, cols, colors, labels_right=None, label_min=0.06, dec_first=0, lab_w=None, style=None,
          guides=True, show_labels=True):
    """100% stacked horizontal bars with thin white separators and direct % labels on wide segments; first row is
    the national total (bold, one rule below it). `labels_right`: list of (header, texts, offset_pt, ha, colour,
    bold) side columns. `lab_w` (pt): draw row labels left-aligned at -lab_w instead of tick labels; `style[i]` is
    "child" to indent a row. Row order: top row first."""
    n = len(rows)
    y = np.arange(n)[::-1]
    left = np.zeros(n)
    for c, col in zip(cols.T, colors):
        ax.barh(y, c, left=left, height=0.74, color=col, edgecolor="white", linewidth=0.6)
        for k, (yi, li, ci) in enumerate(zip(y, left, c)):
            if ci >= label_min:
                txt = f"{ci * 100:.{dec_first if k == 0 else 0}f}"
                ax.text(li + ci / 2, yi, txt, ha="center", va="center", fontsize=5.5, color=text_on(col),
                        fontweight="bold" if k == 0 else "normal")
        left += c
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    if guides:
        ax.xaxis.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axhline(n - 1.5, color=MUTED, lw=0.4)
    if lab_w is None:
        ax.set_yticks(y, rows)
        if ax.get_yticklabels():
            ax.get_yticklabels()[0].set_fontweight("bold")
    else:
        ax.set_yticks([])
        for k, (yi, t) in enumerate(zip(y, rows if show_labels else [])):
            ind = 7 if style and style[k] == "child" else 0
            ax.annotate(t, xy=(0, yi), xycoords=ax.get_yaxis_transform(), xytext=(-lab_w + ind, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=6.5 if k == 0 else 6,
                        fontweight="bold" if k == 0 else "normal", color=INK)
    for head, texts, off, ha, colr, bold in labels_right or []:
        ax.annotate(head, xy=(1, n - 0.5), xycoords=ax.get_yaxis_transform(), xytext=(off, 2),
                    textcoords="offset points", ha=ha, va="bottom", fontsize=6, color=INK2, linespacing=1.0)
        for k, (yi, t) in enumerate(zip(y, texts)):
            ax.annotate(t, xy=(1, yi), xycoords=ax.get_yaxis_transform(), xytext=(off, 0), textcoords="offset points",
                        ha=ha, va="center", fontsize=6, color=colr, fontweight="bold" if (bold or k == 0) else "normal")
    return y


def kha(n):
    return f"{n * pm.HA / 1e3:,.0f}"


def cond_legend(fig, x, y):
    h = [Rectangle((0, 0), 1, 1, fc=C_GOOD), Rectangle((0, 0), 1, 1, fc=C_IND), Rectangle((0, 0), 1, 1, fc=C_POOR)]
    fig.legend(h, [CLASS_NAME[c] for c in CLASSES], loc="upper left", bbox_to_anchor=(x, y), ncol=3, fontsize=6,
               handlelength=1, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)


# ---------------------------------------------------------------- data
RS = scorer.REPORT_SCOPE      # reported class scope: "bio" (hyb = hybrid, a sensitivity analysis)


def hybrid(loc, bio):
    loc = loc.astype(object)
    return np.where(loc.notna() & (loc.astype(str) != "no_data"), loc, bio.astype(object))


def scope_cls(loc, bio, scope=None):
    """class of scope `scope` (default the reported scope): bio, loc or hyb (local where scored, else bioregion)."""
    scope = scope or RS
    return {"bio": lambda: bio, "loc": lambda: loc, "hyb": lambda: hybrid(loc, bio)}[scope]()


def load():
    d = pm.load()
    xy = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet",
                         columns=["pid", "x", "y"])
    d = d.merge(xy, on="pid")
    for y in (2022, 2025):     # reported class (scorer.REPORT_SCOPE; hyb = local where the pixel has a ring, else bioregion)
        d[f"cls_rep_{y}"] = scope_cls(d[f"cls_loc_{y}"], d[f"cls_bio_{y}"])
    an = [f for f in glob.glob(str(paths.RESULTS / "oldfield_scores_allnat" / "*2022_*.parquet")) if "tmp" not in f]
    if an:     # all-untransformed good pool (scoring with DOR_ALL_NATURALS=1), same scope rule as reported class, 2022
        a = pd.concat([pd.read_parquet(f, columns=["pid", "cls_loc", "cls_bio"]) for f in an])
        a["cls_allnat_2022"] = scope_cls(a.cls_loc, a.cls_bio)
        d = d.merge(a[["pid", "cls_allnat_2022"]], on="pid", how="left")
    d["reported"] = ~d.bioregion_id.isin(list(pm.scorer.SKIP))
    d["biome"] = d.bioregion_id.astype(int).map(pc.BIOME).fillna("other")
    g = d.traj_class.map(lambda c: pm.GROUPS.get(int(c)) if pd.notna(c) else None)
    g[d.traj_class.isin([1, 2, 3]) & (d.niaps == 1)] = "invaded candidate"
    d["group"] = g
    d["pop"] = d.reported & d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()
    # gated bioregions (scorer.SKIP): scored but not validated; shown flagged in a supplementary matrix
    d["pop_gated"] = ~d.reported & d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()
    # reported with a caveat (scorer.CAVEAT): a supplementary matrix shows these bioregions alone
    d["pop_caveat"] = d["pop"] & d.bioregion_id.isin(list(pm.scorer.CAVEAT))
    return d


def biome_order(p, min_kha=10):
    """Fixed biome order (BIOME_ORDER), biomes with at least `min_kha` scored area only."""
    a = p.groupby("biome").size() * pm.HA / 1e3
    return [b for b in BIOME_ORDER if a.get(b, 0) >= min_kha]


def class_shares(s):
    s = s.astype(str)
    s = s[s.isin(CLASSES)]       # drops "no_data" and pixels this score run does not cover (NaN)
    return np.array([(s == k).mean() for k in CLASSES]), len(s)


# ---------------------------------------------------------------- extent
def bioregion_labels(d, ax, key=True):
    """Number the reported bioregions on the map (6 pt, white halo) and write the number -> name key."""
    m = _MAPX
    names = pd.read_csv(paths.BIOREGION_NAMES)
    names = dict(zip(names.bioregion_id.astype(int), names.bioregion.str.replace(" Bioregion", "", regex=False)))
    ids = sorted(set(d.loc[d.reported, "bioregion_id"].astype(int)) & set(names) & set(np.unique(m["R"])),
                 key=lambda b: names[b])
    lines, pts = [], []
    for k, b in enumerate(ids, 1):
        lines.append(f"{k}\t{names[b]}")
        pts.append(_interior_point(m["R"] == b, m["xs"], m["ys"]))
    pts = np.array(pts, float)
    u = _units(ax)[0]
    p0 = pts.copy()
    # labels with a neighbour closer than 4.2 mm and a coast within 16 mm move into the sea on a short leader line
    from scipy import ndimage
    dpx, (ii, jj) = ndimage.distance_transform_edt(m["landfull"], return_indices=True)
    xs, ys = m["xs"], m["ys"]
    moved = {}
    for i in range(len(pts)):
        if min(np.hypot(*(pts[i] - pts[j])) for j in range(len(pts)) if j != i) < 4.2 * u:
            c, r = int(round((pts[i][0] - xs[0]) / m["dx"])), int(round((ys[0] - pts[i][1]) / m["dy"]))
            if dpx[r, c] * m["dx"] / u < 16:
                sea = np.array([xs[jj[r, c]], ys[ii[r, c]]])
                dirv = (sea - pts[i]) / max(np.hypot(*(sea - pts[i])), 1e-9)
                moved[i] = sea + dirv * 4.5 * u
    for _ in range(200):      # keep the moved labels 3.4 mm apart
        for i, j in [(a, b) for a in moved for b in moved if a < b]:
            dv = moved[j] - moved[i]
            dd = np.hypot(*dv)
            if dd < 3.4 * u:
                dv = dv / dd if dd > 0 else np.array([0.0, 1.0])
                moved[i] = moved[i] - dv * (3.4 * u - dd) / 2
                moved[j] = moved[j] + dv * (3.4 * u - dd) / 2
    fixed = [i for i in range(len(pts)) if i not in moved]
    for _ in range(100):      # push the other labels apart (3 mm; at most 6 mm from the anchor)
        for a in range(len(fixed)):
            for b in range(a + 1, len(fixed)):
                i, j = fixed[a], fixed[b]
                dv = pts[j] - pts[i]
                dd = np.hypot(*dv)
                if dd < 3.0 * u:
                    dv = dv / dd if dd > 0 else np.array([1.0, 0.0])
                    pts[i] -= dv * (3.0 * u - dd) / 2
                    pts[j] += dv * (3.0 * u - dd) / 2
        off = pts - p0
        nrm = np.hypot(off[:, 0], off[:, 1])
        pts = np.where((nrm > 6 * u)[:, None], p0 + off / np.maximum(nrm, 1e-9)[:, None] * 6 * u, pts)
    for i, q in moved.items():
        ax.plot([p0[i][0], q[0]], [p0[i][1], q[1]], color="#6F6D66", lw=0.3, zorder=4.5, solid_capstyle="butt")
        ax.scatter(*p0[i], s=1.2, color="#6F6D66", lw=0, zorder=4.6)
        pts[i] = q
    for k, (x, y) in enumerate(pts, 1):
        ax.text(x, y, str(k), fontsize=6, color=INK2, ha="center", va="center", zorder=5, path_effects=HALO)
    if key:
        (OUT / "fig1_extent_bioregion_key.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    return len(ids)


def fig1(d, base):
    fig = plt.figure(figsize=(183 * MM, 82 * MM))
    fig1_panels(fig, fig.add_axes([0.0, 0.0, 0.57, 1.0]), fig.add_axes([0.665, 0.11, 0.315, 0.64]), d, base)
    save(fig, "fig1_extent")


def fig1_panels(fig, ax, ax2, d, base, letters="ab"):
    """Extent map (ax) and nested area bars per biome (ax2); shared by fig1 and the combined workflow + extent figure."""
    land, B, ext = base
    draw_base(ax, land, B, ext, bio_lines=True)
    a = grid(d.x.to_numpy(), d.y.to_numpy(), np.full(len(d), pm.HA), ext)
    im = ax.imshow(a, extent=cell_ext(ext), cmap=EARTHY, norm=LogNorm(10, 5000), interpolation="nearest", zorder=2)
    mapcbar(fig, ax, im, "Old-field area (ha per 100 km²,\nlog scale)", ticks=[10, 100, 1000, 5000],
            fmt=matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"), extend="max")
    bioregion_labels(d, ax)
    letter(ax, letters[0], 0.02, 0.95)
    rep = d[d.sanlc_2022.isin([1, 2])]
    tot = d.groupby("biome").size() * pm.HA / 1e3
    nat = rep.groupby("biome").size() * pm.HA / 1e3
    order = [b for b in BIOME_ORDER if tot.get(b, 0) >= 10]
    n = len(order)
    y = np.arange(n)[::-1]
    # neutral greys (the purple of the density map must not double as a category) and two nested bars only; the
    # reported area (> 99% of the not re-converted area) is in the text and the hatched map.
    for vals, hgt, col in ((tot, 0.74, C_BAR[0]), (nat, 0.42, C_BAR[1])):
        ax2.barh(y, vals.reindex(order).fillna(0), height=hgt, color=col, lw=0)
    for yi, b in zip(y, order):
        ax2.text(tot[b] + tot.max() * 0.02, yi, f"{nat.get(b, 0):,.0f}", fontsize=6, color=INK, va="center",
                 ha="left", fontweight="bold")
    ax2.set_yticks(y, [WRAP.get(b, b) for b in order])
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_ylim(-0.6, n + 0.45)
    ax2.set_xlim(0, tot.max() * 1.2)
    ax2.set_xlabel("Area (kha)")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.xaxis.grid(True, color=GRID, lw=0.4)
    ax2.set_axisbelow(True)
    # national row as text: its scale would dwarf the biomes
    T = (len(d), len(rep))
    ax2.annotate("All biomes", xy=(0, n + 0.0), xycoords=ax2.get_yaxis_transform(), xytext=(-4, 0),
                 textcoords="offset points", ha="right", va="center", fontsize=6.5, fontweight="bold", color=INK)
    for k, (v, col) in enumerate(zip(T, C_BAR)):
        for t, off, c, fs in (("■", 3 + 40 * k, col, 7), (f"{v * pm.HA / 1e3:,.0f}", 11 + 40 * k, INK, 6.5)):
            ax2.annotate(t, xy=(0, n), xycoords=ax2.get_yaxis_transform(), xytext=(off, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=fs, fontweight="bold" if fs == 6.5 else "normal", color=c)
    ax2.axhline(n - 0.5, color=MUTED, lw=0.4)
    h = [Rectangle((0, 0), 1, 1, fc=c) for c in C_BAR]
    ax2.legend(h, ["All old fields", "of which, not re-converted by 2022"],
               loc="lower left", bbox_to_anchor=(-0.50, 1.04), fontsize=6, handlelength=1.2, handleheight=0.9,
               labelspacing=0.3, borderaxespad=0, handletextpad=0.5)
    ax2.text(-0.52, 1.0, letters[1], transform=ax2.transAxes, fontsize=8, fontweight="bold", va="top", ha="right", color=INK)


# ---------------------------------------------------------------- trajectory
def fig2(d, base):
    land, B, ext = base
    p = d[d["pop"]]
    fig = plt.figure(figsize=(183 * MM, 84 * MM))
    ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
    draw_base(ax, land, B, ext)
    cand = p.group.isin(POSITIVE).astype(float).to_numpy()
    a = grid(p.x.to_numpy(), p.y.to_numpy(), cand, ext, how="mean") * 100
    im = ax.imshow(a, extent=cell_ext(ext), cmap=GREENS, vmin=0, vmax=40, interpolation="nearest", zorder=2)
    mapcbar(fig, ax, im, "Positive-trend share of\nold-field area (%)", ticks=[0, 20, 40], extend="max",
            ticklabels=["0", "20", "≥ 40"])
    letter(ax, "a", 0.02, 0.95)
    ax2 = fig.add_axes([0.625, 0.20, 0.228, 0.58])
    order = biome_order(p)
    groups = list(C_GROUP)
    sel = [np.ones(len(p), bool)] + [(p.biome == b).to_numpy() for b in order]
    M = np.array([[(p.group[s] == g).mean() for g in groups] for s in sel])
    pos = M[:, :3].sum(1)
    hbars(ax2, ["All assessed"] + [WRAP.get(b, b) for b in order], M, [C_GROUP[g] for g in groups],
          labels_right=[("Positive\ntrend (%)", [f"{v * 100:.0f}" for v in pos], 5, "left", C_POS, True),
                        ("Area\n(kha)", [kha(s.sum()) for s in sel], 60, "right", INK2, False)], label_min=0.07)
    ax2.set_xlabel("Share of assessed old-field area (%)")
    h = [Rectangle((0, 0), 1, 1, fc=C_GROUP[g]) for g in groups]
    lab = [LABEL[g] for g in groups]
    ordr = [0, 3, 1, 4, 2, 5]     # fill the legend row by row
    fig.legend([h[i] for i in ordr], [lab[i] for i in ordr], loc="upper left", bbox_to_anchor=(0.53, 0.985), ncol=3,
               fontsize=6, handlelength=1, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    letter(ax2, "b", -0.55, 1.0)
    save(fig, "fig2_trajectory")


# ---------------------------------------------------------------- condition
def class_grids(p, year, ext):
    """shares (ny, nx, 3) of the three condition classes per 10 km cell, NaN where < 50 ha scored."""
    c = p[f"cls_rep_{year}"].astype(str)
    k = (c != "no_data").to_numpy()
    x, y = p.x.to_numpy()[k], p.y.to_numpy()[k]
    return np.stack([grid(x, y, (c[k] == cl).astype(float).to_numpy(), ext, how="mean") for cl in CLASSES], -1)


def dominant_rgba(S):
    """hue = largest class, tint = plurality (< 50 %), full colour = majority (>= 50 %)."""
    img = np.zeros(S.shape[:2] + (4,))
    ok = ~np.isnan(S[..., 0])
    dom = np.nanargmax(np.where(ok[..., None], S, -1), -1)
    mx = np.nanmax(np.where(ok[..., None], S, -1), -1)
    for k, c in enumerate(CLASSES):
        for strong, col in enumerate(TINT[c]):
            m = ok & (dom == k) & ((mx >= 0.5) == bool(strong))
            img[m] = (*to_rgb(col), 1.0)
    return img


def cond_bars(fig, ax2, p, year, wrap=True):
    order = biome_order(p)
    rows, M, nn = ["All assessed"], [], []
    s, n = class_shares(p[f"cls_rep_{year}"])
    M.append(s)
    nn.append(n)
    for b in order:
        s, n = class_shares(p.loc[p.biome == b, f"cls_rep_{year}"])
        if n * pm.HA < 10_000:      # < 10 kha scored
            order = [o for o in order if o != b]
            continue
        rows.append(WRAP.get(b, b) if wrap else b)
        M.append(s)
        nn.append(n)
    hbars(ax2, rows, np.array(M), [C_GOOD, C_IND, C_POOR], dec_first=1,
          labels_right=[("Area (kha)", [kha(n) for n in nn], 6, "left", INK2, False)])
    ax2.set_xlabel(f"Share of assessed area, {year} (%)")


def fig3(d, base, year=2022):
    """Main condition figure = ternary map; dominant-class, small-multiples and bivariate maps are alternatives."""
    land, B, ext = base
    p = d[d["pop"]]
    S = class_grids(p, year, ext)
    _variant_fig(d, base, year, S, "ternary", f"fig3_condition_{year}")
    fig3_dominant(d, base, year, S)
    fig3_alt(d, base, year, S)
    _variant_fig(d, base, year, S, "bivariate", f"fig3_condition_{year}_alt_bivariate")


def fig3_dominant(d, base, year, S):
    """Alternative: dominant class x strength (hue = largest class, light tint = plurality, full colour = majority)."""
    land, B, ext = base
    p = d[d["pop"]]
    fig = plt.figure(figsize=(183 * MM, 84 * MM))
    ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
    draw_base(ax, land, B, ext, south=0.34, block_mm=27.5, pad_right=190_000)
    ax.imshow(dominant_rgba(S), extent=cell_ext(ext), interpolation="nearest", zorder=2)
    swatch_matrix(ax, "Dominant condition\nclass in cell")
    letter(ax, "a", 0.02, 0.95)
    ax2 = fig.add_axes([0.625, 0.20, 0.228, 0.58])
    cond_bars(fig, ax2, p, year)
    cond_legend(fig, 0.53, 0.985)
    letter(ax2, "b", -0.55, 1.0)
    save(fig, f"fig3_condition_{year}_alt_dominant")


def fig3_alt(d, base, year, S):
    """Alternative: one share map per class (identical 0-100 % scale), biome bars underneath."""
    land, B, ext = base
    p = d[d["pop"]]
    fig = plt.figure(figsize=(183 * MM, 124 * MM))
    for k, c in enumerate(CLASSES):
        ax = fig.add_axes([k * 0.335 + 0.003, 0.44, 0.33, 0.55])
        draw_base(ax, land, B, ext, south=0.30, block_mm=12.8, anchor="N", scale=k == 0, hatch=k == 0,
                  lesotho_label=k == 0)
        cm = LinearSegmentedColormap.from_list(c, ["#F6F5F2", ALT_END[c]])
        im = ax.imshow(S[..., k] * 100, extent=cell_ext(ext), cmap=cm, vmin=0, vmax=100, interpolation="nearest", zorder=2)
        mapcbar(fig, ax, im, f"{CLASS_NAME[c]} share (%)", ticks=[0, 50, 100])
        letter(ax, "abc"[k], 0.02, 0.92)
    ax2 = fig.add_axes([0.20, 0.075, 0.50, 0.26])
    cond_bars(fig, ax2, p, year, wrap=False)
    letter(ax2, "d", -0.17, 1.0)
    cond_legend(fig, 0.20, 0.395)
    save(fig, f"fig3_condition_{year}_alt_small_multiples")


# ---------------------------------------------------------------- ternary and bivariate maps
def _lab(col):
    """sRGB hex -> CIELAB (D65)."""
    c = np.array(to_rgb(col))
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]]) @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _srgb(lab):
    """CIELAB (D65) -> sRGB in 0-1 (clipped)."""
    fy = (lab[0] + 16) / 116
    f = np.array([fy + lab[1] / 500, fy, fy - lab[2] / 200])
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) * 27 / 24389) * np.array([0.95047, 1.0, 1.08883])
    c = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]]) @ xyz
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(c, 0, 1)


# ternary balance scheme (Schoeley 2021): vertex colours mixed in CIELAB by barycentric weights
V_TERN = {"good": C_GOOD, "indistinguishable": "#EAE5D8", "poor": C_POOR}


def tern_colour(w):
    """colour of the composition w = (near-natural, indeterminate, severely degraded) as a '#rrggbb' mix in Lab."""
    lab = sum(wi * _lab(V_TERN[c]) for wi, c in zip(w, CLASSES))
    return _srgb(lab)


def tern_cells(k):
    """the k * k sub-triangles of the ternary diagram: (barycentric vertices, centroid composition)."""
    out = []
    for a in range(k):                                          # up-pointing: a + b + c = k - 1
        for b in range(k - a):
            c = k - 1 - a - b
            out.append((np.array([(a, b, c + 1), (a, b + 1, c), (a + 1, b, c)]) / k,
                        np.array([a + 1 / 3, b + 1 / 3, c + 1 / 3]) / k))
    for a in range(k - 1):                                      # down-pointing: a + b + c = k - 2
        for b in range(k - 1 - a):
            c = k - 2 - a - b
            out.append((np.array([(a + 1, b + 1, c), (a + 1, b, c + 1), (a, b + 1, c + 1)]) / k,
                        np.array([a + 2 / 3, b + 2 / 3, c + 2 / 3]) / k))
    return out


def tern_rgba(S, k=4, centre=None):
    """discretised ternary colours (centre of the sub-triangle holding each cell); `centre`: optional composition
    to centre the scheme on (perturbation by the inverse closed composition; not used in the figures)."""
    ok = ~np.isnan(S[..., 0])
    P = np.where(ok[..., None], S, 1 / 3)
    if centre is not None:
        P = np.clip(P, 0.005, None) / np.asarray(centre)
        P = P / P.sum(-1, keepdims=True)
    x = P * k * 0.9999 + 0.0001 * k / 3                         # keep exact lattice points inside a triangle
    ab = np.minimum(np.floor(x), k - 1).astype(int)
    s = ab.sum(-1)
    img = np.zeros(S.shape[:2] + (4,))
    cache = {}
    for idx in zip(*np.nonzero(ok)):
        a, b, c = ab[idx]
        if (a, b, c) not in cache:
            tri = (a + b + c == k - 1)
            cen = (np.array([a + 1 / 3, b + 1 / 3, c + 1 / 3]) if tri else np.array([a + 2 / 3, b + 2 / 3, c + 2 / 3])) / k
            cache[(a, b, c)] = tern_colour(cen / cen.sum())
        img[idx] = (*cache[(a, b, c)], 1.0)
    del s
    return img


def ternary_legend(ax, comp, k, title, side=24.0):
    """Ternary key in the south-east ocean: coloured sub-triangles, the map cells as small dots, white 50 % lines and
    one class name at each corner (corner = 100 % of that class). Edge ticks are left out: with three axes they read
    as a second set of corner labels. Vertices: near-natural bottom left, severely degraded bottom right,
    indeterminate top."""
    u, xr, yb = _units(ax)
    T = side * u
    xl, yl = xr - 6.0 * u - T, yb + 16.0 * u
    V = {"good": np.array([xl, yl]), "poor": np.array([xl + T, yl]), "indistinguishable": np.array([xl + T / 2, yl + T * 0.866])}
    xy = lambda w: w[0] * V["good"] + w[1] * V["indistinguishable"] + w[2] * V["poor"]  # noqa: E731
    for verts, cen in tern_cells(k):
        ax.add_patch(Polygon([xy(v) for v in verts], fc=tern_colour(cen / cen.sum()), ec=tern_colour(cen / cen.sum()), lw=0.2, zorder=6))   # no seams: only the 50 % lines show
    for a, b in (((0.5, 0.5, 0), (0.5, 0, 0.5)), ((0.5, 0.5, 0), (0, 0.5, 0.5)), ((0.5, 0, 0.5), (0, 0.5, 0.5))):
        p, q = xy(a), xy(b)                                     # the 50 % lines of each class
        ax.plot([p[0], q[0]], [p[1], q[1]], color="white", lw=0.7, zorder=6.5)
    ok = ~np.isnan(comp[:, 0])
    pts = np.array([xy(w) for w in comp[ok]])
    ax.scatter(pts[:, 0], pts[:, 1], s=0.7, color="#111111", alpha=0.16, lw=0, zorder=7)   # map cells
    ax.plot([xl, xl + T, xl + T / 2, xl], [yl, yl, yl + T * 0.866, yl], color=MUTED, lw=0.4, zorder=7)
    ax.text(xl - 2.0 * u, yl - 1.0 * u, "Near-\nnatural", fontsize=6, ha="left", va="top", color=C_GOOD, fontweight="bold",
            linespacing=1.0, zorder=7)
    ax.text(xl + T + 2.0 * u, yl - 1.0 * u, "Severely\ndegraded", fontsize=6, ha="right", va="top", color=C_POOR,
            fontweight="bold", linespacing=1.0, zorder=7)
    ax.text(xl + T / 2, yl + T * 0.866 + 1.0 * u, "Indeterminate", fontsize=6, ha="center", va="bottom", color="#6F6D66",
            fontweight="bold", zorder=7)
    ax.text(xl + T / 2, yl - 7.6 * u, "Corner = 100% of the class; white lines = 50%;\ndots = map cells", fontsize=5.5, ha="center", va="top",
            color=INK2, zorder=7)
    ax.text(xl - 2.5 * u, yl + T * 0.5, title, fontsize=6, ha="right", va="center", color=INK, linespacing=1.1, zorder=7)


def bivariate_colour(a, b):
    """3 x 3 bivariate scheme (Stevens): Lab mix of a neutral, the near-natural blue (weight a) and the degraded red (b)."""
    n0, nb, nr = _lab("#E8E6E0"), _lab(C_GOOD), _lab(C_POOR)
    return _srgb(n0 + a * (nb - n0) + b * (nr - n0))


BIV_LEVEL = (0.0, 0.5, 1.0)       # share of the colour mixed in per class (low, medium, high)
BIV_BREAKS = (0.2, 0.5)           # near-natural / degraded share classes: < 20 %, 20-50 %, >= 50 %


def biv_rgba(S):
    ok = ~np.isnan(S[..., 0])
    ix = np.digitize(np.where(ok, S[..., 0], 0), BIV_BREAKS)
    iy = np.digitize(np.where(ok, S[..., 2], 0), BIV_BREAKS)
    lut = {(i, j): (*bivariate_colour(BIV_LEVEL[i], BIV_LEVEL[j]), 1.0) for i in range(3) for j in range(3)}
    img = np.zeros(S.shape[:2] + (4,))
    for i in range(3):
        for j in range(3):
            if (i, j) != (2, 2):                                # both >= 50 % cannot happen (shares sum to <= 100 %)
                img[ok & (ix == i) & (iy == j)] = lut[(i, j)]
    return img


def bivariate_legend(ax, title):
    u, xr, yb = _units(ax)
    s = 5.4                                                     # square size, mm
    gx, gy = xr - (4.0 + 3 * s) * u, yb + 21.5 * u              # lower-left corner of the 3 x 3 key
    for i in range(3):
        for j in range(3):
            x0, y0 = gx + i * s * u, gy + j * s * u
            if (i, j) == (2, 2):
                ax.add_patch(Rectangle((x0, y0), s * u, s * u, fc="white", ec=C_SKIP_HATCH, hatch="//////", lw=0.3, zorder=6))
            else:
                ax.add_patch(Rectangle((x0, y0), s * u, s * u, fc=bivariate_colour(BIV_LEVEL[i], BIV_LEVEL[j]), ec="white",
                                       lw=0.4, zorder=6))
    lab = ("< 20", "20–50", "≥ 50")
    for i in range(3):
        ax.text(gx + (i + 0.5) * s * u, gy - 0.8 * u, lab[i], fontsize=6, ha="center", va="top", color=INK2, zorder=7)
        ax.text(gx - 0.8 * u, gy + (i + 0.5) * s * u, lab[i], fontsize=6, ha="right", va="center", color=INK2, zorder=7)
    ax.annotate("", xy=(gx + 3 * s * u, gy - 5.2 * u), xytext=(gx, gy - 5.2 * u), arrowprops=dict(arrowstyle="-|>", lw=0.5,
                color=C_GOOD, mutation_scale=5, shrinkA=0, shrinkB=0), zorder=7)
    ax.text(gx + 1.5 * s * u, gy - 5.9 * u, "Near-natural (%)", fontsize=6, ha="center", va="top", color=C_GOOD, fontweight="bold",
            zorder=7)
    ax.text(xr - 3.0 * u, gy + 3 * s * u + 1.0 * u, "Severely" + chr(10) + "degraded (%) ↑", fontsize=6, ha="right", va="bottom", color=C_POOR,
            fontweight="bold", linespacing=1.0, zorder=7)
    ax.text(xr - 3.0 * u, gy - 9.6 * u, "Hatched: impossible\n(shares sum to ≤ 100%)", fontsize=6, ha="right", va="top",
            color=INK2, linespacing=1.05, zorder=7)
    ax.text(xr - 2.0 * u, gy + 3 * s * u + 6.2 * u, title, fontsize=6, ha="right", va="bottom", color=INK, linespacing=1.05,
            zorder=7)


def _variant_fig(d, base, year, S, kind, name, k=4):
    land, B, ext = base
    p = d[d["pop"]]
    fig = plt.figure(figsize=(183 * MM, 84 * MM))
    ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
    draw_base(ax, land, B, ext, south=0.50, block_mm=40.0, pad_right=260_000, scale_pos=(62.0, 3.0))
    if kind == "ternary":
        ax.imshow(tern_rgba(S, k), extent=cell_ext(ext), interpolation="nearest", zorder=2)
        ternary_legend(ax, S.reshape(-1, 3), k, f"Condition mix{chr(10)}in cell (share{chr(10)}of assessed area)")
    else:
        ax.imshow(biv_rgba(S), extent=cell_ext(ext), interpolation="nearest", zorder=2)
        bivariate_legend(ax, f"Condition mix{chr(10)}in cell (% of{chr(10)}assessed area)")
    letter(ax, "a", 0.02, 0.95)
    ax2 = fig.add_axes([0.625, 0.20, 0.228, 0.58])
    cond_bars(fig, ax2, p, year)
    cond_legend(fig, 0.53, 0.985)
    letter(ax2, "b", -0.55, 1.0)
    save(fig, name)


# ---------------------------------------------------------------- trajectory x condition
PANELS_MAIN = (("rep", "Stable untransformed references"),)   # main figure: the stable reference only
PANELS_REF = (("rep", "Stable untransformed references"), ("allnat", "All untransformed references"))  # sensitivity
PANELS_SCOPE = (("bio", "Bioregion-wide references"), ("loc", "Local references (local buffer around each 1 km cell)"))


def fig4(d, year=2022, panels=PANELS_MAIN, name="fig4_matrix", same_pixels=False, pop="pop"):
    """`same_pixels`: only pixels classed by every panel's score (the scope comparison uses the same pixels).
    `pop`: population column ("pop_gated" = the unreported, gated bioregions)."""
    p = d[d[pop]].copy()
    if same_pixels:
        for sc, _ in panels:
            p = p[p[f"cls_{sc}_{year}"].astype(str) != "no_data"]
    groups = list(C_GROUP)
    p["pooled"] = np.where(p.group.isin(POSITIVE), "all improving", "other")
    # optional second panel (2022 -> 2025 persistence), drawn only with env FIG5_PERSIST=1
    persist = year == 2022 and name == "fig4_matrix" and os.environ.get("FIG5_PERSIST") == "1"
    n = len(panels)
    w_mm = 183 if n > 1 else 150
    fig, axs = plt.subplots(1, n + persist, figsize=(w_mm * MM, 64 * MM if persist else 66 * MM), sharey=True,
                            gridspec_kw={"wspace": 0.34 if n == 1 else 0.42,
                                         "width_ratios": [1] * n + ([0.62] if persist else [])})
    axs = np.atleast_1d(axs)
    rows = ["Positive trend (all)"] + [LABEL[g] for g in groups]
    style = [None] + ["child"] * 3 + [None] * 3
    for ax, (sc, title), let in zip(axs, panels, "ab"):
        M, nn = [], []
        for sel in [p.pooled == "all improving"] + [p.group == g for g in groups]:
            s, nk = class_shares(p.loc[sel, f"cls_{sc}_{year}"])
            M.append(s)
            nn.append(nk)
        hbars(ax, rows, np.array(M), [C_GOOD, C_IND, C_POOR], lab_w=76, show_labels=ax is axs[0], style=style,
              labels_right=[("Area (kha)", [kha(nk) for nk in nn], 6, "left", INK2, False)])
        ax.set_xlabel(f"Share of area in each condition class, {year} (%)")
        if n > 1:
            ax.text(0, 1.1, title, transform=ax.transAxes, fontsize=7, color=INK, ha="left", va="bottom")
        ax.axhline(2.5, color=MUTED, lw=0.4, ls=(0, (2, 2)))
        if ax is axs[0]:     # letter above the row labels, left aligned with them
            ax.annotate(let, xy=(0, 1), xycoords="axes fraction", xytext=(-76, 9 if n == 1 else 20),
                        textcoords="offset points", fontsize=8, fontweight="bold", ha="left", va="bottom", color=INK)
        else:
            ax.annotate(let, xy=(0, 1), xycoords="axes fraction", xytext=(-2, 20 if n > 1 else 9),
                        textcoords="offset points", fontsize=8, fontweight="bold", ha="right", va="bottom", color=INK)
    if persist:
        ax = axs[n]
        # reported class (scorer.REPORT_SCOPE); matched benchmark = points outside the reference pool, matched on
        # bioregion and distance from the threshold (numbers/headline_numbers.py, "nonstable_1725")
        q = p[(p.cls_rep_2022.astype(str).isin(CLASSES)) & (p.cls_rep_2025.astype(str).isin(CLASSES))]
        t = {g: {cl: float((q.loc[(q.group == g) & (q.cls_rep_2022 == cl), "cls_rep_2025"] == cl).mean())
                 for cl in ("good", "poor")} for g in groups}
        hp = json.loads((paths.RESULTS / "headline_numbers.json").read_text())[RS]["persistence"]
        rb = {f"{cl} in 2022": {"improving": {"observed": hp[f"{cl} in 2022"]["old_fields_observed"],
                                              "natural_expected_matched": hp[f"{cl} in 2022"]["nonstable_1725"]["matched_expected"]}}
              for cl in ("good", "poor")}
        y = np.arange(len(groups))[::-1]
        lowest = min(v for cl in ("good", "poor") for v in
                     [t[g][cl] for g in groups] + [
                         rb[f"{cl} in 2022"]["improving"]["observed"], rb[f"{cl} in 2022"]["improving"]["natural_expected_matched"]])
        x_lo = min(0.6, np.floor((lowest - 0.03) * 10) / 10)        # axis starts at 0.6 unless a value is lower
        ax.hlines(list(y) + [6], x_lo, 1.0, color=GRID, lw=0.5, zorder=0)       # guide through every row
        for cls, col, off, mk in (("good", C_GOOD, 0.14, "o"), ("poor", C_POOR, -0.14, "s")):   # shape too, for CVD
            v = [t[g][cls] for g in groups]
            ax.scatter(v, y + off, s=12, marker=mk, color=col, zorder=3, lw=0)
            # top row: all positive-trend land (filled) and untransformed points matched on bioregion and
            # distance from the threshold (open)
            m = rb[f"{cls} in 2022"]["improving"]
            o, e = m["observed"], m["natural_expected_matched"]
            ax.plot([o, e], [6 + off] * 2, color=col, lw=0.6, zorder=2)
            ax.scatter(o, 6 + off, s=12, marker=mk, color=col, zorder=3, lw=0)
            ax.scatter(e, 6 + off, s=12, marker=mk, facecolor="white", edgecolor=col, lw=0.8, zorder=3)
            for xv, bold in ((o, True), (e, False)):      # green labels above their markers, brown below
                ax.text(xv, 6 + off + (0.2 if off > 0 else -0.2), f"{xv * 100:.0f}", color=col, fontsize=6, ha="center",
                        va="bottom" if off > 0 else "top", fontweight="bold" if bold else "normal")
        ax.set_xlim(x_lo - 0.02, 1.04)
        ax.set_ylim(-0.5, 6.85)
        tk = [x_lo, (x_lo + 1) / 2, 1.0]
        ax.set_xticks(tk, [f"{v * 100:.0f}" for v in tk])
        ax.set_xlabel("Same class in 2025 as in 2022 (%)")
        ax.xaxis.grid(True, color=GRID, lw=0.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.axhline(2.5, color=MUTED, lw=0.4, ls=(0, (2, 2)))
        ax.axhline(5.5, color=MUTED, lw=0.4)
        hh = [plt.Line2D([], [], marker="o", ls="", mfc=C_GOOD, mec=C_GOOD, ms=3.5),
              plt.Line2D([], [], marker="s", ls="", mfc=C_POOR, mec=C_POOR, ms=3.2),
              (plt.Line2D([], [], marker="o", ls="", mfc="white", mec=C_GOOD, ms=3.5),
               plt.Line2D([], [], marker="s", ls="", mfc="white", mec=C_POOR, ms=3.2))]
        ax.legend(hh, ["Near-natural in 2022", "Severely degraded in 2022", "Open: matched untransformed land"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="upper right",
                  bbox_to_anchor=(1.02, -0.27), fontsize=6, handletextpad=0.3, labelspacing=0.3, borderaxespad=0,
                  frameon=False)
        letter(ax, "abc"[n], -0.02, 1.0)
    if n == 1:
        # right margin leaves room for the "Area (kha)" column when the persistence panel is off
        fig.subplots_adjust(left=0.25, right=0.985 if persist else 0.87, top=0.83, bottom=0.31 if persist else 0.2)
        cond_legend(fig, 0.25, 0.985)
    else:
        fig.subplots_adjust(left=0.19, right=0.91, top=0.80, bottom=0.30)
        h = [Rectangle((0, 0), 1, 1, fc=c) for c in (C_GOOD, C_IND, C_POOR)]
        fig.legend(h, [CLASS_NAME[c] for c in CLASSES], loc="lower center", ncol=3, fontsize=6, handlelength=1,
                   bbox_to_anchor=(0.5, 0.0))
    save(fig, f"{name}_{year}")


def main():
    only = set(os.environ.get("FIGS", "1,2,3,4").split(","))
    d = load()
    base = basemap()
    if "1" in only:
        fig1(d, base)
    if "2" in only:
        fig2(d, base)
    for y in (2022, 2025):
        if "3" in only:
            fig3(d, base, y)
        if "4" in only:
            fig4(d, y)
            if f"cls_allnat_{y}" in d:
                fig4(d, y, PANELS_REF, "figS8_matrix_reference")
            fig4(d, y, PANELS_SCOPE, "figS6_matrix_scope", same_pixels=True)
            if f"cls_allnat_{y}" in d:
                fig4(d, y, PANELS_REF, "figS7_matrix_caveat_bioregions", pop="pop_caveat")
    print("figures in", OUT)


if __name__ == "__main__":
    main()
