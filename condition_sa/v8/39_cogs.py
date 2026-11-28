"""Export the national v8 condition (2022, 2025), its change, and the GPP/SVH trajectory as 8 small COGs.

Pixels: every abandoned (secondary-natural, sec_nat_1990rc == 10) 30 m pixel in national/data/aef/abandoned/points.parquet.
Grid: that of code/data/trajectory_classification_30m.tif (EPSG:4326, 60759 x 43973, 0.000269493 deg);
cell = (floor((lat - t.f)/t.e), floor((lon - t.c)/t.a)) from each pixel's own lon/lat (every pixel -> a unique cell).
Inputs: v8/results/v8_final/<year>_*.parquet (pid, bioregion_id, v8 = final 0-1 condition; joined to the points on pid) and
v8/results/trajectory_gpp_svh.parquet (script 30; joined on lon5/lat5 = round(lon/lat, 5); gridded by the points' lon/lat).
Output: v8/results/cogs/<name>.tif (+ README.md), single band, integer-packed, nodata outside the data, real = stored*scale
(also stored in the band scale/offset, description and tags):
  v8_2022, v8_2025         uint8,  nodata 255,  round(v8*200) 0..200            scale 0.005
  v8_change_2022_2025      int8,   nodata -128, round((v8_2025-v8_2022)*100)    scale 0.01   (both years valid)
  traj_class               uint8,  nodata 0,    1..7 (class definitions in the tags and README)
  gpp_slope                int16,  nodata -32768, round(slope*100)              scale 0.01
  svh_slope                int16,  nodata -32768, round(slope*1000)             scale 0.001
  gpp_p, svh_p             uint8,  nodata 255,  round(p*200) 0..200             scale 0.005 (p = 0.05 -> 10)
Pixels in bioregions in deploy.SKIP (and NaN v8) are nodata in the three condition rasters; trajectory rasters are not masked.
Memory: the 2.67 G-cell grid is never allocated. Per variable the pixels are sorted by 512 x 512 block and written to a sparse
tiled temporary GTiff, then converted with the COG driver (ZSTD, PREDICTOR=YES, 512 blocks, overviews: MODE for classes,
AVERAGE otherwise). The ZSTD level (9 vs 15) is chosen by trying both on svh_slope. Finishes with a COG check and a
5,000-pixel round-trip against the parquet values.
Run: pixi run python v8/39_cogs.py
"""
import glob
import shutil
import time

import numpy as np
import pandas as pd
import rasterio
import rasterio.shutil
from rasterio.windows import Window

import deploy
import lib

AEF = lib.HERE.parent / "national" / "data" / "aef" / "abandoned"
FINAL = lib.HERE / "results" / "v8_final"
TRAJ = lib.HERE / "results" / "trajectory_gpp_svh.parquet"
GRID = lib.HERE.parents[1] / "data" / "trajectory_classification_30m.tif"
OUT = lib.HERE / "results" / "cogs"
TMP = OUT / "_tmp"
B = 512

TRAJ_CLASSES = ("1 = GPP and SVH both significantly increasing ('improving'); 2 = GPP increasing, SVH no trend; "
                "3 = SVH increasing, GPP no trend; 4 = stable (no significant trend in either); "
                "5 = GPP decreasing, SVH not decreasing (may be increasing); 6 = SVH decreasing, GPP not decreasing "
                "(may be increasing); 7 = GPP and SVH both decreasing (30_trajectory_gpp_svh.classify: decreasing "
                "overrides increasing). Mann-Kendall p < 0.05 with Theil-Sen slope sign, GPP and SVH 2000-2022; "
                "a series with any missing year counts as stable.")
SRC_COND = "v8/results/v8_final/{y}_*.parquet (v8, final calibrated 0-1 condition)"
SRC_TRAJ = "v8/results/trajectory_gpp_svh.parquet (script 30_trajectory_gpp_svh.py)"
# name: (dtype, nodata, scale, valid test lo/hi stored, source column key, description, units/meaning, source)
SPEC = {
    "v8_2022": ("uint8", 255, 0.005, "v8 condition 2022 (0-1)", "Condition (v8, 0 = poor, 1 = reference-like), 2022 embeddings", SRC_COND.format(y=2022)),
    "v8_2025": ("uint8", 255, 0.005, "v8 condition 2025 (0-1)", "Condition (v8, 0 = poor, 1 = reference-like), 2025 embeddings", SRC_COND.format(y=2025)),
    "v8_change_2022_2025": ("int8", -128, 0.01, "v8 change 2025 - 2022 (-1..1)", "v8_2025 minus v8_2022; positive = condition improved; only where both years valid", "v8_2022 and v8_2025"),
    "traj_class": ("uint8", 0, 1.0, "GPP/SVH trajectory class (1-7)", TRAJ_CLASSES, SRC_TRAJ),
    "gpp_slope": ("int16", -32768, 0.01, "GPP Theil-Sen slope per year, 2000-2022", "Theil-Sen slope of annual GPP, 2000-2022, per year, in the GPP source units", SRC_TRAJ),
    "svh_slope": ("int16", -32768, 0.001, "SVH Theil-Sen slope per year, 2000-2022", "Theil-Sen slope of annual short-vegetation height, 2000-2022, per year, in the SVH source units", SRC_TRAJ),
    "gpp_p": ("uint8", 255, 0.005, "GPP Mann-Kendall p-value", "Two-sided Mann-Kendall p of annual GPP 2000-2022 (stored 10 = 0.05)", SRC_TRAJ),
    "svh_p": ("uint8", 255, 0.005, "SVH Mann-Kendall p-value", "Two-sided Mann-Kendall p of annual SVH 2000-2022 (stored 10 = 0.05)", SRC_TRAJ),
}
CLIP = {"uint8": (0, 254), "int8": (-127, 127), "int16": (-32767, 32767)}


def encode(name, real):
    """Real values (float, NaN = missing) -> (stored ints, valid mask)."""
    dt, nod, sc = SPEC[name][:3]
    ok = np.isfinite(real)
    lo, hi = {"v8_2022": (0, 200), "v8_2025": (0, 200), "gpp_p": (0, 200), "svh_p": (0, 200), "v8_change_2022_2025": (-100, 100),
              "traj_class": (1, 7)}.get(name, CLIP[dt])
    st = np.clip(np.rint(np.where(ok, real / sc, 0)), lo, hi)
    return st.astype(dt), ok


def load():
    t = time.time()
    pts = pd.read_parquet(AEF / "points.parquet", columns=["pid", "lon", "lat", "bioregion_id"])
    print(f"points {len(pts):,} ({time.time() - t:.0f}s)", flush=True)
    with rasterio.open(GRID) as g:
        tf, W, H = g.transform, g.width, g.height
    col = np.floor((pts["lon"].to_numpy() - tf.c) / tf.a).astype(np.int64)
    row = np.floor((pts["lat"].to_numpy() - tf.f) / tf.e).astype(np.int64)
    assert col.min() >= 0 and col.max() < W and row.min() >= 0 and row.max() < H
    pts["row"], pts["col"] = row.astype(np.int32), col.astype(np.int32)
    skip = pts["bioregion_id"].isin(list(deploy.SKIP)).to_numpy()
    pid = pts["pid"].to_numpy()
    order = np.argsort(pid)
    cond = {}
    for y in (2022, 2025):
        parts = [pd.read_parquet(s, columns=["pid", "v8"]) for s in sorted(glob.glob(str(FINAL / f"{y}_*.parquet"))) if "tmp" not in s]
        d = pd.concat(parts, ignore_index=True)
        v = np.full(len(pts), np.nan, np.float32)
        pos = np.searchsorted(pid[order], d["pid"].to_numpy())
        assert (pid[order][np.minimum(pos, len(pid) - 1)] == d["pid"].to_numpy()).all()
        v[order[pos]] = d["v8"].to_numpy(np.float32)
        v[skip] = np.nan
        print(f"v8 {y}: {len(d):,} scored, {np.isfinite(v).sum():,} valid after SKIP ({time.time() - t:.0f}s)", flush=True)
        cond[y] = v
    tr = pd.read_parquet(TRAJ)
    pts["lon5"], pts["lat5"] = np.round(pts["lon"], 5), np.round(pts["lat"], 5)
    m = pts[["lon5", "lat5"]].reset_index().merge(tr, on=["lon5", "lat5"], how="inner")
    assert not m["index"].duplicated().any()
    lost = len(tr) - len(m)
    print(f"trajectory rows {len(tr):,}; joined {len(m):,}; failed to join {lost:,}", flush=True)
    real = {"v8_2022": (np.arange(len(pts)), cond[2022]), "v8_2025": (np.arange(len(pts)), cond[2025])}
    ch = (cond[2025].astype(np.float64) - cond[2022]).astype(np.float32)
    real["v8_change_2022_2025"] = (np.arange(len(pts)), ch)
    idx = m["index"].to_numpy()
    for n, c in (("traj_class", "traj_class"), ("gpp_slope", "gpp_slope"), ("svh_slope", "svh_slope"), ("gpp_p", "gpp_p"), ("svh_p", "svh_p")):
        real[n] = (idx, m[c].to_numpy(np.float64))
    return pts[["row", "col"]], tf, W, H, real, lost


def write_tmp(path, name, rows, cols, stored, tf, W, H):
    """Sparse tiled temporary GTiff; only 512 x 512 windows holding data are written."""
    dt, nod = SPEC[name][:2]
    key = (rows // B).astype(np.int64) * ((W + B - 1) // B) + cols // B
    o = np.argsort(key, kind="stable")
    key, r, c, s = key[o], rows[o], cols[o], stored[o]
    cuts = np.flatnonzero(np.diff(key)) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, len(key)]
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=1, dtype=dt, crs="EPSG:4326", transform=tf, nodata=nod,
                       tiled=True, blockxsize=B, blockysize=B, compress="DEFLATE", SPARSE_OK="TRUE", BIGTIFF="YES") as dst:
        for a, b in zip(starts, ends):
            r0, c0 = int(r[a] // B) * B, int(c[a] // B) * B
            blk = np.full((min(B, H - r0), min(B, W - c0)), nod, dt)
            blk[r[a:b] - r0, c[a:b] - c0] = s[a:b]
            dst.write(blk, 1, window=Window(c0, r0, blk.shape[1], blk.shape[0]))
    return len(starts)


def to_cog(tmp, out, name, level):
    opts = dict(driver="COG", COMPRESS="ZSTD", LEVEL=level, PREDICTOR="YES", BLOCKSIZE=B, OVERVIEWS="AUTO",
                OVERVIEW_RESAMPLING="MODE" if name == "traj_class" else "AVERAGE", SPARSE_OK="TRUE", NUM_THREADS="ALL_CPUS",
                BIGTIFF="IF_SAFER")
    rasterio.shutil.copy(tmp, out, **opts)


def tag(path, name):
    dt, nod, sc, desc, meaning, src = SPEC[name]
    with rasterio.open(path, "r+") as ds:
        ds.scales, ds.offsets = (sc,), (0.0,)
        ds.set_band_description(1, desc)
        ds.update_tags(1, meaning=meaning, units="class" if name == "traj_class" else "see meaning", scale=str(sc), offset="0",
                       encoding="real = stored * scale", source=src)


def check_cog(path):
    with rasterio.open(path) as ds:
        info = ds.profile
        ov = ds.overviews(1)
        ok = bool(ov) and ds.block_shapes[0] == (B, B) and info["compress"].lower() == "zstd" and info.get("tiled")
        layout = ds.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")
    assert ok, f"{path.name}: overviews {ov}, blocks {info.get('blockxsize')}x{info.get('blockysize')}, {info['compress']}"
    return f"overviews {ov}, blocks {B}x{B}, ZSTD, layout {layout}"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    rc, tf, W, H, real, lost = load()
    rows_all, cols_all = rc["row"].to_numpy(), rc["col"].to_numpy()
    enc = {}
    for n, (idx, v) in real.items():
        st, ok = encode(n, v)
        i = idx[ok]
        r, c = rows_all[i], cols_all[i]
        assert len(np.unique(r.astype(np.int64) * W + c)) == len(r), f"duplicate cells in {n}"
        enc[n] = (r, c, st[ok], v[ok])
    del real
    level = 9
    n = "svh_slope"                                     # level trial on the least compressible raster
    tmp = TMP / f"{n}.tif"
    nb = write_tmp(tmp, n, *enc[n][:3], tf, W, H)
    sz = {}
    for lv in (9, 15):
        t = time.time()
        p = TMP / f"{n}_L{lv}.tif"
        to_cog(tmp, p, n, lv)
        sz[lv] = (p.stat().st_size, time.time() - t)
        p.unlink()
    print(f"ZSTD level trial on {n}: " + ", ".join(f"L{k} {v[0] / 1e6:.1f} MB {v[1]:.0f}s" for k, v in sz.items()), flush=True)
    if sz[15][0] < 0.97 * sz[9][0] and sz[15][1] < 120:
        level = 15
    print(f"using LEVEL={level}", flush=True)
    tmp.unlink()
    rows = []
    for n, (r, c, st, v) in enc.items():
        t = time.time()
        tmp, out = TMP / f"{n}.tif", OUT / f"{n}.tif"
        nb = write_tmp(tmp, n, r, c, st, tf, W, H)
        tag(tmp, n)                                     # tags/scale travel through the COG copy
        to_cog(tmp, out, n, level)
        tmp.unlink()
        with rasterio.open(out) as ds:
            assert ds.scales[0] == SPEC[n][2] and ds.nodata == SPEC[n][1]
        rows.append(dict(file=out.name, dtype=SPEC[n][0], valid=len(st), dec_min=st.min() * SPEC[n][2], dec_max=st.max() * SPEC[n][2],
                         MB=out.stat().st_size / 1e6, blocks=nb))
        print(f"{n}: {len(st):,} px, {nb:,} blocks, {time.time() - t:.0f}s; {check_cog(out)}", flush=True)
    shutil.rmtree(TMP)
    summ = pd.DataFrame(rows)
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    rng = np.random.default_rng(0)                      # round-trip against the source parquet values
    for n, (r, c, st, v) in enc.items():
        sel = rng.choice(len(r), 5000, replace=False)
        sc = SPEC[n][2]
        with rasterio.open(OUT / f"{n}.tif") as ds:
            got = np.array([ds.read(1, window=Window(int(c[k]), int(r[k]), 1, 1))[0, 0] for k in sel], np.float64)
        lo, hi = {"uint8": (0, 200), "int8": (-100, 100), "int16": (-32767, 32767)}[SPEC[n][0]]
        if n == "traj_class":
            lo, hi = 1, 7
        err = np.abs(got * sc - np.clip(v[sel], lo * sc, hi * sc)).max()   # clip = the encoding range
        print(f"self-check {n}: max abs error {err:.3g} (limit {sc / 2:.3g}) {'OK' if err <= sc / 2 + 1e-6 else 'FAIL'}")
    readme(summ, lost, level)
    print(f"done in {time.time() - t0:.0f}s")


def readme(summ, lost, level):
    L = ["# Abandoned-land condition and trajectory COGs (South Africa)", "",
         "Single-band Cloud-Optimised GeoTIFFs on the grid of `code/data/trajectory_classification_30m.tif` (EPSG:4326, 60759 x 43973, "
         f"0.000269493 deg ~ 30 m). ZSTD level {level}, predictor, 512 x 512 tiles, overviews (MODE for `traj_class`, AVERAGE otherwise). "
         "Written by `v8/39_cogs.py`.", "",
         "Pixels are abandoned (secondary natural, `sec_nat_1990rc == 10`) 30 m pixels only; everything else is nodata. Bioregions in "
         "`deploy.SKIP` are excluded (nodata) from the three condition rasters; trajectory rasters are not masked by bioregion.", "",
         "Decode: real = stored * scale (offset 0; also set as the band scale/offset).", "",
         "| file | dtype | nodata | scale | meaning | source |", "|---|---|---|---|---|---|"]
    for n, (dt, nod, sc, desc, meaning, src) in SPEC.items():
        L.append(f"| {n}.tif | {dt} | {nod} | {sc} | {meaning} | {src} |")
    L += ["", "Trajectory classes: " + TRAJ_CLASSES, "",
          "`v8_change_2022_2025` = round((v8_2025 - v8_2022) * 100), only where both years are valid. p-values: stored 10 = 0.05.", "",
          f"Trajectory rows that did not match a pixel in points.parquet: {lost:,}.", ""]
    (OUT / "README.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
