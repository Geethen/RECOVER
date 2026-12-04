"""Writes the 25 km hexagon summary the explorer app (results/map_layers/gee_load.js) shows at national zoom.

Same pixel domain and class rules as export_layers.py (export_layers.load). Hexagons are pointy-top, 25 km across
the flats (side 14.43 km, 541 km2), laid out in the South African Albers equal-area projection (central meridian
25, standard parallels -24 and -33) and written in EPSG:4326. Only hexagons holding old fields are written.

Attributes (shapefile names, at most 10 characters):
  hex_id    "q_r" axial index
  of_kha    old-field area (thousand ha); of_pct = old-field share of the hexagon area (%)
  n_cls     old-field pixels with a condition class (reported bioregions)
  c1..c3    near-natural / indeterminate / severely degraded shares of those pixels (0-1); cls_dom = most common (1-3)
  dor       mean DoR of those pixels; ci = mean condition index (DoR rescaled with the national spline)
  g1..g6    trajectory group shares of the old-field pixels (classes_2022 b2 order); grp_dom = most common (1-6)
  pos       positive-trend share (groups 1-3, as the article counts them: NIAPS = 0 and a condition class)
  gpp, svh  mean Theil-Sen slopes
Condition fields (c1-c3, cls_dom, dor, ci) are -9999 where n_cls = 0.

Output: results/map_layers/hex_25km.zip (shapefile; upload as a table asset, e.g. projects/<p>/assets/RECOVER/hex_25km)
Run: pixi run python workflow/maps/hex_layers.py
"""
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon

import paths

el = paths.load_script("maps/export_layers.py", "el")

ALBERS = "+proj=aea +lat_1=-24 +lat_2=-33 +lat_0=0 +lon_0=25 +datum=WGS84 +units=m +no_defs"
FLAT = 25_000.0
S = FLAT / np.sqrt(3)                       # side length (m)
HEX_HA = 1.5 * np.sqrt(3) * S ** 2 / 1e4
NODATA = -9999.0
GROUPS = ["both up", "GPP only", "height only", "invaded candidate", "stable", "degrading"]
CLS = ["good", "indistinguishable", "poor"]


def hex_index(x, y):
    """Axial (q, r) of the pointy-top hexagon holding each point (cube rounding)."""
    q = (np.sqrt(3) / 3 * x - y / 3) / S
    r = (2 / 3 * y) / S
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fx = (dx > dy) & (dx > dz)
    fz = ~fx & (dz >= dy)
    rx = np.where(fx, -ry - rz, rx)
    rz = np.where(fz, -rx - ry, rz)
    return rx.astype(np.int64), rz.astype(np.int64)


def hexagon(q, r, back):
    cx, cy = S * np.sqrt(3) * (q + r / 2), S * 1.5 * r
    ang = np.deg2rad(30 + 60 * np.arange(6))
    lon, lat = back.transform(cx + S * np.cos(ang), cy + S * np.sin(ang))
    return Polygon(zip(lon, lat))


def main():
    d, *_ = el.load()
    x, y = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True).transform(d.lon.to_numpy(), d.lat.to_numpy())
    q, r = hex_index(x, y)
    d["hq"], d["hr"] = q, r
    ok = (d.reported & (d.cls != "no_data")).to_numpy()
    d["ok"] = ok
    for k, c in enumerate(CLS, 1):
        d[f"c{k}"] = ((d.cls == c) & ok).astype(float)
    for k, g in enumerate(GROUPS, 1):
        d[f"g{k}"] = (d.group == g).astype(float)
    d["pos"] = (d.group.isin(GROUPS[:3]) & (d.niaps == 0) & ok).astype(float)
    d["dor_ok"] = np.where(ok, d.dor, 0.0)
    d["ci_ok"] = np.where(ok, d["index"], 0.0)
    g = d.groupby(["hq", "hr"])
    t = pd.DataFrame({"n": g.size(), "n_cls": g.ok.sum()})
    for k in (1, 2, 3):
        t[f"c{k}"] = g[f"c{k}"].sum() / t.n_cls
    t["dor"] = g.dor_ok.sum() / t.n_cls
    t["ci"] = g.ci_ok.sum() / t.n_cls
    for k in range(1, 7):
        t[f"g{k}"] = g[f"g{k}"].mean()
    t["pos"] = g.pos.mean()
    t["gpp"], t["svh"] = g.gpp_slope.mean(), g.svh_slope.mean()
    t["of_kha"] = t.n * el.HA / 1000
    t["of_pct"] = 100 * t.n * el.HA / HEX_HA
    t["cls_dom"] = np.argmax(t[["c1", "c2", "c3"]].to_numpy(), 1) + 1
    t["grp_dom"] = np.argmax(t[[f"g{k}" for k in range(1, 7)]].to_numpy(), 1) + 1
    none = t.n_cls == 0
    t.loc[none, ["c1", "c2", "c3", "dor", "ci", "cls_dom"]] = NODATA
    hq, hr = t.index.get_level_values(0).to_numpy(), t.index.get_level_values(1).to_numpy()
    back = Transformer.from_crs(ALBERS, "EPSG:4326", always_xy=True)
    t["hex_id"] = [f"{a}_{b}" for a, b in zip(hq, hr)]
    t["n_cls"] = t.n_cls.astype(int)
    cols = ["hex_id", "of_kha", "of_pct", "n_cls", "c1", "c2", "c3", "cls_dom", "dor", "ci",
            "g1", "g2", "g3", "g4", "g5", "g6", "grp_dom", "pos", "gpp", "svh"]
    gdf = gpd.GeoDataFrame(t[cols].round(5).reset_index(drop=True),
                           geometry=[hexagon(a, b, back) for a, b in zip(hq, hr)], crs="EPSG:4326")
    out = paths.RESULTS / "map_layers" / "hex_25km"
    out.mkdir(exist_ok=True)
    gdf.to_file(out / "hex_25km.shp")
    z = out.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.iterdir()):
            f.write(p, p.name)
    for p in out.iterdir():
        p.unlink()
    out.rmdir()
    cl = t[~none]
    shares = [(cl[f"c{k}"] * cl.n_cls).sum() / cl.n_cls.sum() * 100 for k in (1, 2, 3)]
    print(f"wrote {z} ({len(gdf):,} hexagons); old-field {t.of_kha.sum():.1f} kha; classes % "
          f"{[round(float(v), 1) for v in shares]}; positive-trend {(t.pos * t.n).sum() * el.HA / 1000:.1f} kha")


if __name__ == "__main__":
    main()
