"""Worked example: two old fields with the same trajectory and opposite condition classes, on dated imagery.

Both blocks have a positive trajectory (GPP and height up, 2000-2022, not on NIAPS invasions).
  rows       a  "recovered": Eastern Fynbos-Renosterveld near Gqeberha, near-natural in 2022 and 2025
             b  "still degraded": Albany Thicket / Sub-Escarpment Savanna, severely degraded in 2022 and 2025
             (300 m blocks picked from the national pixels: >= 90% both up, >= 90% one class in both years; then
             checked on the imagery: other near-natural candidates with strong height gains were pine stands)
  columns    Landsat 5 1988-1990 and 1999-2001 (30 m), Esri Wayback c. 2010 and latest (0.5 m); old fields of the
             1960s maps outlined in yellow, the example block dashed white
             condition: DoR of each block pixel, 2022, against its threshold (reported class, scorer.REPORT_SCOPE:
             bioregion class; with DOR_REPORT_SCOPE=hyb local references where the pixel has a ring, else bioregion)
             trend: block mean GPP and short-vegetation height, % of their 2000-2004 mean, with Theil-Sen lines

Inputs: data/points/example_imagery/ (figures/example_imagery.py), data/extracted/aef/abandoned/points.parquet,
        results/oldfield_scores/, results/oldfield_scores_thresholds_<year>.json, results/trajectory_gpp_svh.parquet,
        data/external/abandoned_ag_gpp_2000_2022_SA_filled.parquet
Outputs: results/figures/fig_example_sites.{pdf,png}
Run: pixi run python workflow/figures/fig_example_sites.py
"""
import glob
import json

import duckdb
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image
from scipy import stats
from scipy.spatial import cKDTree

import paths
import scorer
import shared

RS = scorer.REPORT_SCOPE      # "bio"; hyb = local where the pixel has a ring, else bioregion

pf = paths.load_script("figures/main_figures.py", "pf")
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
CCLS = {"good": pf.C_GOOD, "indistinguishable": pf.C_IND, "poor": pf.C_POOR}
IMG = paths.POINTS / "example_imagery"
RAW = paths.EXTERNAL / "abandoned_ag_gpp_2000_2022_SA_filled.parquet"
YEARS = np.arange(2000, 2023)
R = 6378137.0
ROWS = {"recovered": "Positive trend and near-natural in 2022",
        "degraded": "Positive trend but severely degraded in 2022"}
C_FIELD, C_BLOCK = "#F2D33B", "white"


def merc(lon, lat):
    return np.radians(lon) * R, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * R


def site_pixels(lon, lat, half_m):
    """Old-field pixels in the square (any SANLC class), the 300 m block of the centre, classes and scores."""
    dl = half_m / 111_000 * 1.6
    pts = duckdb.sql(f"""select pid, lon, lat, x, y, niaps, bioregion_id, sanlc_2022 from
        '{(paths.EXTRACTED / 'aef' / 'abandoned' / 'points.parquet').as_posix()}'
        where lon between {lon - dl} and {lon + dl} and lat between {lat - dl} and {lat + dl}""").df()
    c = pts.iloc[np.argmin((pts.lon - lon) ** 2 + (pts.lat - lat) ** 2)]
    pts["block"] = (np.floor(pts.x / 300) == np.floor(c.x / 300)) & (np.floor(pts.y / 300) == np.floor(c.y / 300))
    ids = ",".join(map(str, pts.loc[pts.block, "pid"]))
    for y in (2022, 2025):
        s = duckdb.sql(f"""select pid, r_km, dor_loc, lo_loc, hi_loc, cls_loc, dor_bio, lo_bio, hi_bio, cls_bio
            from '{(paths.RESULTS / 'oldfield_scores').as_posix()}/{y}_*.parquet' where pid in ({ids})""").df()
        thr = json.loads((paths.RESULTS / f"oldfield_scores_thresholds_{y}.json").read_text())
        if RS == "hyb":
            use = s.cls_loc.notna() & (s.cls_loc.astype(str) != "no_data")
        else:     # bio: never the local score; loc: always
            use = pd.Series(RS == "loc", index=s.index)
        b = str(int(pts.bioregion_id.iloc[0]))
        s[f"dor_{y}"] = np.where(use, s.dor_loc, s.dor_bio)
        s[f"thr_{y}"] = np.where(use, thr[b]["loc"], thr[b]["bio"])
        s[f"cls_{y}"] = np.where(use, s.cls_loc, s.cls_bio)
        pts = pts.merge(s[["pid", f"dor_{y}", f"thr_{y}", f"cls_{y}"]], on="pid", how="left")
    pts["lon5"], pts["lat5"] = pts.lon.round(5), pts.lat.round(5)
    tr = duckdb.sql(f"""select lon5, lat5, traj_class from '{(paths.RESULTS / 'trajectory_gpp_svh.parquet').as_posix()}'
        where lon5 between {lon - dl} and {lon + dl} and lat5 between {lat - dl} and {lat + dl}""").df()
    return pts.merge(tr, on=["lon5", "lat5"], how="left")


def series(p):
    b = p[p.block]
    cols = ", ".join([f"GPP_{y}" for y in YEARS] + [f"SVH_{y}" for y in YEARS])
    lo, hi, la, ha = b.lon.min() - 1e-5, b.lon.max() + 1e-5, b.lat.min() - 1e-5, b.lat.max() + 1e-5
    r = duckdb.sql(f"""select round(longitude, 5) lon5, round(latitude, 5) lat5, {cols} from '{RAW.as_posix()}'
        where longitude between {lo} and {hi} and latitude between {la} and {ha}""").df()
    r = r.merge(b[["lon5", "lat5"]], on=["lon5", "lat5"])
    g = r[[f"GPP_{y}" for y in YEARS]].to_numpy(float).mean(0)
    h = r[[f"SVH_{y}" for y in YEARS]].to_numpy(float).mean(0)
    return 100 * g / g[:5].mean(), 100 * h / h[:5].mean(), len(r)


def outline(ax, p, ext, sel, color, ls="-", lw=0.9):
    """Contour of the 30 m pixels in `sel` (Web Mercator, 5 m grid)."""
    x, y = merc(p.lon.to_numpy(), p.lat.to_numpy())
    xs = np.linspace(ext[0], ext[1], 360)
    ys = np.linspace(ext[2], ext[3], 360)
    X, Y = np.meshgrid(xs, ys)
    half = 15.5 / np.cos(np.radians(p.lat.mean()))          # half a 30 m pixel in Mercator metres
    t = cKDTree(np.c_[x[sel], y[sel]])
    d, _ = t.query(np.c_[X.ravel(), Y.ravel()], p=np.inf)
    ax.contour(X, Y, (d <= half).reshape(X.shape).astype(float), levels=[0.5], colors=[color], linewidths=lw,
               linestyles=ls)


def tile(ax, site, t, p, lon, lat, half_m, first):
    im = np.asarray(Image.open(IMG / t["file"]).convert("RGB"))
    cx, cy = merc(lon, lat)
    h = half_m / np.cos(np.radians(lat))
    ext = (cx - h, cx + h, cy - h, cy + h)
    ax.imshow(im, extent=ext, interpolation="nearest" if t["res_m"] >= 30 else "bilinear")
    outline(ax, p, ext, np.ones(len(p), bool), C_FIELD, lw=0.8)
    outline(ax, p, ext, p.block.to_numpy(), C_BLOCK, ls="dashed", lw=0.8)
    ax.set_xlim(ext[:2]), ax.set_ylim(ext[2:])
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    src = "Landsat 5" if t["res_m"] >= 30 else "Wayback"
    ax.set_title(f"{t['date']}\n{src}, {t['res_m']:g} m", fontsize=6, color=INK2, pad=2, linespacing=1.1)
    if first:       # 200 m scale bar, bottom left
        x0, y0 = ext[0] + 0.07 * 2 * h, ext[2] + 0.08 * 2 * h
        ax.plot([x0, x0 + 200 / np.cos(np.radians(lat))], [y0, y0], color="white", lw=1.6, solid_capstyle="butt")
        ax.text(x0, y0 + 0.04 * 2 * h, "200 m", color="white", fontsize=5.5, va="bottom")
    if t["res_m"] < 30:     # Esri attribution on every World Imagery Wayback tile
        ax.text(ext[1] - 0.03 * 2 * h, ext[2] + 0.03 * 2 * h, "Esri, Maxar,\nEarthstar Geographics", color="white",
                fontsize=4.5, linespacing=1.0, ha="right", va="bottom", alpha=0.9)


def trend_panel(ax, g, h):
    ends = {}
    for v, c, lab in ((g, pf.C_GROUP["both up"], "GPP"), (h, "#5E5A52", "Height")):   # trend colours, not condition
        ax.plot(YEARS, v, color=c, lw=0.6, alpha=0.45)
        ax.scatter(YEARS, v, s=3, color=c, lw=0, zorder=3)
        sl, ic, *_ = stats.theilslopes(v, YEARS)
        ax.plot(YEARS, ic + sl * YEARS, color=c, lw=1.2)
        ends[lab] = [ic + sl * 2022, sl, c]
    sep = 0.30 * (max(g.max(), h.max()) - min(g.min(), h.min()))     # keep the two end labels apart
    (yg, _, _), (yh, _, _) = ends["GPP"], ends["Height"]
    if abs(yh - yg) < sep:
        mid, s = (yh + yg) / 2, np.sign(yh - yg) or 1.0
        ends["Height"][0], ends["GPP"][0] = mid + s * sep / 2, mid - s * sep / 2
    for lab, (y, sl, c) in ends.items():
        ax.text(2022.6, y, f"{lab}\n{sl * 10:+.0f} pp/10 yr", color=c, fontsize=5.5, va="center", ha="left",
                linespacing=1.0)
    ax.axhline(100, color=MUTED, lw=0.4, ls=(0, (2, 2)))
    ax.set_xlim(1999, 2022.5)
    ax.set_xticks([2000, 2010, 2020])
    ax.set_ylabel("Block mean (2000–2004 = 100)", fontsize=6)
    ax.tick_params(labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def dor_panel(ax, p, rng):
    b = p[p.block & p.dor_2022.notna()]
    for k, y in enumerate((2022,)):
        d = (b[f"dor_{y}"] - b[f"thr_{y}"]).to_numpy()
        c = b[f"cls_{y}"].astype(str).map(CCLS).fillna(MUTED).to_numpy()
        ax.scatter(k + rng.uniform(-0.22, 0.22, len(d)), d, s=2.2, c=c, lw=0, alpha=0.8)
        ax.plot([k - 0.28, k + 0.28], [np.median(d)] * 2, color=INK, lw=1.1)
        cl = b[f"cls_{y}"].astype(str)
        top = cl.mode()[0]
        ax.text(k, ax.get_ylim()[1] - 0.005, f"{(cl == top).mean() * 100:.0f}%", color=CCLS.get(top, MUTED),
                fontsize=5.5, ha="center", va="top", fontweight="bold")
    ax.axhline(0, color=INK, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks([0], ["2022"])
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylabel("Pixel DoR − threshold", fontsize=6)
    ax.tick_params(labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def locator(ax, sites):
    """Inset: South Africa (Natural Earth 110 m, shipped with pyogrio's test fixtures, as the Lesotho mask in figures/main_figures.py) with
    the two sites; lon/lat axes scaled by cos(29 deg) so the outline is not stretched."""
    from pathlib import Path

    import geopandas as gpd
    import pyogrio
    g = gpd.read_file(Path(pyogrio.__file__).parent / "tests" / "fixtures" / "naturalearth_lowres" /
                      "naturalearth_lowres.shp")
    col = [c for c in g.columns if c.lower() in ("name", "admin")][0]
    for name, fc in (("South Africa", "#EDEBE6"), ("Lesotho", "white")):
        g[g[col] == name].plot(ax=ax, color=fc, edgecolor=MUTED, linewidth=0.4)
    for k, s in enumerate(sites.values()):
        ax.plot(s["lon"], s["lat"], "o", ms=1.8, color=INK, zorder=3)
        ax.annotate("ab"[k], (s["lon"], s["lat"]), xytext=((-7, -5) if k == 0 else (6, 4)), textcoords="offset points",
                    fontsize=6, fontweight="bold", color=INK, ha="center", va="center",
                    arrowprops={"arrowstyle": "-", "lw": 0.4, "color": INK, "shrinkA": 1, "shrinkB": 1.5})
    ax.set_xlim(16.3, 33.1)
    ax.set_ylim(-35.0, -22.0)
    ax.set_aspect(1 / np.cos(np.radians(29)))
    ax.set_axis_off()


def main():
    idx = json.loads((IMG / "index.json").read_text())
    half = idx["half_m"]
    rng = np.random.default_rng(1)
    data = {}
    for site, s in idx["sites"].items():
        p = site_pixels(s["lon"], s["lat"], half)
        g, h, n = series(p)
        data[site] = (p, g, h, n)
        b = p[p.block]
        print(site, "block px", len(b), "series px", n, "both-up", round((b.traj_class == 1).mean(), 2),
              "niaps", int(b.niaps.sum()), {y: b[f"cls_{y}"].value_counts(normalize=True).round(2).to_dict()
                                             for y in (2022, 2025)})
    lim = (min(float((d[0].dor_2022 - d[0].thr_2022).min()) for d in data.values()) - 0.01,
           max(float((d[0]["dor_2022"] - d[0]["thr_2022"]).max()) for d in data.values()) + 0.05)

    fig = plt.figure(figsize=(183 * MM, 94 * MM))
    W, H = 183.0, 94.0
    ax_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    tw, gap, x0 = 25.0, 1.2, 2.0
    for r, (site, s) in enumerate(idx["sites"].items()):
        p, g, h, n = data[site]
        yb = 49.0 if r == 0 else 8.0
        fig.text(x0 / W, (yb + tw + 8.0) / H, f"{'ab'[r]}", fontsize=8, fontweight="bold", color=INK)
        fig.text((x0 + 4) / W, (yb + tw + 8.0) / H, f"{ROWS[site]}  ({s['lat']:.3f}°, {s['lon']:.3f}°)",
                 fontsize=7, color=INK)
        for k, t in enumerate(s["tiles"]):
            ax = ax_(x0 + k * (tw + gap), yb, tw, tw)
            tile(ax, site, t, p, s["lon"], s["lat"], half, k == 0)
        xa = x0 + 4 * (tw + gap) + 10           # condition first, then trend
        ax = ax_(xa, yb + 2, 9, tw - 4)
        ax.set_ylim(*lim)
        dor_panel(ax, p, rng)
        ax.set_title("Stage 1: DoR", fontsize=6, color=INK2, pad=2)
        ax = ax_(xa + 21, yb + 2, 25, tw - 4)
        trend_panel(ax, g, h)
        ax.set_title("Stage 2: trend", fontsize=6, color=INK2, pad=2)
    locator(ax_(152, 77.5, 22, 16), idx["sites"])
    hh = [Line2D([], [], color=C_FIELD, lw=1), Line2D([], [], color="#777777", lw=1, ls=(0, (2, 1.2))),
          Line2D([], [], marker="o", ls="", color=pf.C_GOOD, ms=3), Line2D([], [], marker="o", ls="", color=pf.C_IND, ms=3),
          Line2D([], [], marker="o", ls="", color=pf.C_POOR, ms=3)]
    fig.legend(hh, ["Old-field pixels (1960s maps)", "Analysed 300 m block", "Near-natural", "Indeterminate",
                    "Severely degraded"], loc="lower center", ncol=5, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.4, columnspacing=1.2)
    pf.save(fig, "fig_example_sites")


if __name__ == "__main__":
    main()
