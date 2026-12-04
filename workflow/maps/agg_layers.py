"""Writes the ~2.7 km summary layer the explorer app (results/map_layers/gee_load.js) shows when zoomed out.

Same pixel domain and class rules as export_layers.py (export_layers.load). Each output cell is a 100 x 100 block of
the 30 m layer grid (0.0269 deg, ~2.7 km), aligned with the COGs. Bands (float32, nodata -9999):
  b1  of   share of the cell's 30 m pixels that are old fields (0-1)
  b2  c1   near-natural share of the old-field pixels with a condition class (reported bioregions only)
  b3  c2   indeterminate share
  b4  c3   severely degraded share
  b5  dor  mean DoR of those pixels
  b6-b11 g1-g6  trajectory group shares of the old-field pixels (1 both up ... 6 degrading, as classes_2022 b2)
  b12 gpp  mean Theil-Sen GPP slope; b13 svh  mean Theil-Sen SVH slope
  b14 ci   mean condition index (DoR rescaled to 0-1 with the national monotone spline; condition_2022 b5)
c1-c3, dor and ci are nodata in cells without a classed pixel. Upload as one image asset (pyramiding MEAN), e.g.
projects/<p>/assets/RECOVER/agg_2p7km; the app names the bands itself.

Output: results/map_layers/agg_2p7km.tif
Run: pixi run python workflow/maps/agg_layers.py
"""
import numpy as np
import rasterio

import paths

el = paths.load_script("maps/export_layers.py", "el")

F = 100
NODATA = -9999.0
NAMES = ["of", "c1", "c2", "c3", "dor", "g1", "g2", "g3", "g4", "g5", "g6", "gpp", "svh", "ci"]
GROUPS = ["both up", "GPP only", "height only", "invaded candidate", "stable", "degrading"]
CLS = ["good", "indistinguishable", "poor"]


def main():
    d, tf, W, H = el.load()
    w, h = -(-W // F), -(-H // F)
    cell = (d.row.to_numpy() // F) * w + d.col.to_numpy() // F
    n = w * h
    count = lambda m: np.bincount(cell[m], minlength=n).astype(float)   # noqa: E731
    total = count(np.ones(len(d), bool))
    ok = (d.reported & (d.cls != "no_data")).to_numpy()
    ncls = count(ok)
    out = np.full((len(NAMES), n), NODATA, np.float32)
    has, hasc = total > 0, ncls > 0
    out[0, has] = total[has] / (F * F)
    for k, c in enumerate(CLS):
        out[1 + k, hasc] = count(ok & (d.cls == c).to_numpy())[hasc] / ncls[hasc]
    dor = np.bincount(cell[ok], weights=d.dor.to_numpy(float)[ok], minlength=n)
    out[4, hasc] = dor[hasc] / ncls[hasc]
    ci = np.bincount(cell[ok], weights=d["index"].to_numpy(float)[ok], minlength=n)
    out[13, hasc] = ci[hasc] / ncls[hasc]
    for k, g in enumerate(GROUPS):
        out[5 + k, has] = count((d.group == g).to_numpy())[has] / total[has]
    for b, col in ((11, "gpp_slope"), (12, "svh_slope")):
        v = d[col].to_numpy(float)
        m = np.isfinite(v)
        s, c = np.bincount(cell[m], weights=v[m], minlength=n), count(m)
        out[b, c > 0] = s[c > 0] / c[c > 0]
    t = rasterio.Affine(tf.a * F, 0, tf.c, 0, tf.e * F, tf.f)
    p = paths.RESULTS / "map_layers" / "agg_2p7km.tif"
    with rasterio.open(p, "w", driver="GTiff", width=w, height=h, count=len(NAMES), dtype="float32",
                       crs="EPSG:4326", transform=t, nodata=NODATA, compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256) as ds:
        ds.write(out.reshape(len(NAMES), h, w))
        for i, nm in enumerate(NAMES, 1):
            ds.set_band_description(i, nm)
    # check: old-field area and class shares re-aggregate to the national totals
    of_kha = (out[0, has] * F * F).sum() * el.HA / 1000
    nat = [(out[1 + k, hasc] * ncls[hasc]).sum() / ncls.sum() * 100 for k in range(3)]
    print(f"wrote {p} ({w} x {h} cells, {int(has.sum()):,} with old fields); old-field {of_kha:.1f} kha; "
          f"classes % {[round(x, 1) for x in nat]}")


if __name__ == "__main__":
    main()
