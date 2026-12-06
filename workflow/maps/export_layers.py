"""Exports the 2022 condition and trend layers as three multi-band COGs for Google Earth Engine.

The layers hold the numbers the article reports. The pixel domain and the class rule are those of
numbers/headline_numbers.py with the reported scope scorer.REPORT_SCOPE ("bio", the bioregion scope):
  * pixels: old-field 30 m pixels (data/extracted/aef/abandoned/points.parquet) that SANLC 2022 maps as class 1 or
    2 (natural or secondary natural) and that have a GPP/SVH trend class (results/trajectory_gpp_svh_hr.parquet,
    joined on lon/lat rounded to 5 decimals);
  * condition: the bioregion-scope DoR of scoring/score_oldfields.py (results/oldfield_scores/2022_*.parquet:
    dor_bio, lo_bio, hi_bio, cindex_bio) against the bioregion Youden threshold
    (results/oldfield_scores_thresholds_2022.json, key "bio"); class = near-natural if the interval is above the
    threshold, severely degraded if below, indeterminate if it contains the threshold (the score files call
    these good, poor and indistinguishable);
  * condition bands are nodata in bioregions in scorer.SKIP (not reported) and where the class is "no_data";
  * trend group: both up, GPP only, height only, stable, degrading; "invaded candidate" = positive trend
    (classes 1-3) on a NIAPS pixel.
Only 2022 is exported: the article reports 2022.

Grid: data/external/trajectory_classification_30m.tif (EPSG:4326, 0.000269493 deg), extended north by whole rows
to cover the re-extracted northern Limpopo pixels. Outputs in results/map_layers/ (ZSTD, predictor, 512 x 512
tiles, overviews; real value = stored * scale):
  condition_2022.tif     uint16, nodata 65535, scale 1e-4: dor, dor_lo, dor_hi, dor_threshold, condition_index
  classes_2022.tif       uint8,  nodata 0:  condition_class (1 near-natural, 2 indeterminate, 3 severely degraded),
                         trajectory_group (1 GPP and height increased, 2 only GPP, 3 only height, 4 invaded candidate,
                         5 no significant trend, 6 decline), traj_class (1-7, trends_mann_kendall.classify)
  trends_2000_2022.tif   int16,  nodata -32768: gpp_slope (scale 0.01), svh_slope (0.001), gpp_p, svh_p (1e-4)
plus README.md (band table, decoding, GEE upload steps) and gee_snippet.js (Code Editor snippet). The explorer app
gee_load.js is built separately by maps/build_app.py.
Checks (the README is written only if all pass): every domain pixel has a score row with the same bioregion; no
value is clipped by the encoding; the written classes raster is read back block by block, its set cells must equal
the domain, and its class shares and areas per trend group must match results/headline_numbers.json (bio, 2022);
5,000 random pixels per file are read back and compared with the unrounded source.

Inputs: data/extracted/aef/abandoned/points.parquet, data/external/trajectory_classification_30m.tif,
  results/trajectory_gpp_svh.parquet, results/trajectory_gpp_svh_hr.parquet, results/oldfield_scores/2022_*.parquet,
  results/oldfield_scores_thresholds_2022.json, results/headline_numbers.json
Outputs: results/map_layers/ (the three COGs, README.md, gee_snippet.js)
Run: pixi run python workflow/maps/export_layers.py
"""
import glob
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.shutil
from rasterio.windows import Window

import paths
import scorer
import shared

R = paths.RESULTS
PTS = paths.EXTRACTED / "aef" / "abandoned" / "points.parquet"
GRID = paths.EXTERNAL / "trajectory_classification_30m.tif"
OUT = R / "map_layers"
TMP = OUT / "_tmp"
B = 512
HA = 0.09                                     # ha per 30 m pixel
YEAR = 2022
SCOPE = scorer.REPORT_SCOPE

CLASS_CODES = {"good": 1, "indistinguishable": 2, "poor": 3}
CLASS_NAMES = {1: "near-natural", 2: "indeterminate", 3: "severely degraded"}
GROUP_CODES = {"both up": 1, "GPP only": 2, "height only": 3, "invaded candidate": 4, "stable": 5, "degrading": 6}
GROUPS = {1: "both up", 2: "GPP only", 3: "height only", 4: "stable", 5: "degrading", 6: "degrading", 7: "degrading"}
TRAJ = ("1 GPP and SVH both increasing; 2 GPP increasing, SVH no trend; 3 SVH increasing, GPP no trend; 4 no trend in "
        "either; 5 GPP decreasing; 6 SVH decreasing; 7 both decreasing (Mann-Kendall p < 0.05 with Theil-Sen sign, "
        "2000-2022; decreasing overrides increasing)")

# file: (dtype, nodata, pyramiding, [(band, scale, description)])
FILES = {
    f"condition_{YEAR}": ("uint16", 65535, "MEAN", [
        ("dor", 1e-4, f"Degree of regeneration (DoR) {YEAR}, raw, bioregion-wide references, 0-1; class thresholds and intervals use this scale"),
        ("dor_lo", 1e-4, "Lower bound of the 95% uncertainty interval of the DoR (bootstrap of the reference and contrast pools)"),
        ("dor_hi", 1e-4, "Upper bound of the 95% uncertainty interval of the DoR (bootstrap of the reference and contrast pools)"),
        ("dor_threshold", 1e-4, "Class threshold of the bioregion (raw DoR; maximum Youden's J, reference points vs converted points)"),
        ("condition_index", 1e-4, "DoR rescaled to 0-1 for map display (monotone spline, Supplementary Note S3); not comparable between bioregions; classes use the raw dor")]),
    f"classes_{YEAR}": ("uint8", 0, "MODE", [
        ("condition_class", 1, "Condition class: 1 near-natural (interval above threshold), 2 indeterminate "
                               "(interval contains threshold), 3 severely degraded (interval below threshold)"),
        ("trajectory_group", 1, "Trajectory group 2000-2022: 1 GPP and height increased, 2 only GPP increased, 3 only height increased, "
                                "4 invaded candidate (increase on a NIAPS-mapped invasion), 5 no significant trend, 6 decline"),
        ("traj_class", 1, "GPP/SVH trajectory class: " + TRAJ)]),
    "trends_2000_2022": ("int16", -32768, "MEAN", [
        ("gpp_slope", 0.01, "Theil-Sen slope of annual GPP 2000-2022 (GPP units per year)"),
        ("svh_slope", 0.001, "Theil-Sen slope of annual short-vegetation height 2000-2022 (m per year)"),
        ("gpp_p", 1e-4, "Two-sided Mann-Kendall p of annual GPP 2000-2022"),
        ("svh_p", 1e-4, "Two-sided Mann-Kendall p of annual SVH 2000-2022")]),
}
RANGE = {"uint16": (0, 65534), "uint8": (1, 254), "int16": (-32767, 32767)}


def classify(lo, hi, thr):                     # same rule as scoring/score_oldfields.classify, with string labels
    return np.where(~np.isfinite(lo) | ~np.isfinite(thr), "no_data",
                    np.where(lo > thr, "good", np.where(hi < thr, "poor", "indistinguishable")))


def load():
    t = time.time()
    pts = pd.read_parquet(PTS, columns=["pid", "lon", "lat", "niaps", "sanlc_2022", "bioregion_id"])
    pts = pts[pts.sanlc_2022.isin([1, 2])]
    pts["lon5"], pts["lat5"] = np.round(pts.lon, 5), np.round(pts.lat, 5)
    hr = pd.read_parquet(R / "trajectory_gpp_svh_hr.parquet", columns=["lon5", "lat5", "traj_class"])
    tr = pd.read_parquet(R / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5", "gpp_slope", "svh_slope", "gpp_p", "svh_p"])
    d = pts.merge(hr, on=["lon5", "lat5"], how="inner")
    d = d[d.traj_class.notna()]
    n0 = len(d)
    d = d.merge(tr, on=["lon5", "lat5"], how="left")
    assert len(d) == n0, "trajectory tables have duplicate lon5/lat5 keys"
    print(f"domain {len(d):,} pixels; slopes missing for {d.gpp_slope.isna().sum():,} ({time.time() - t:.0f}s)", flush=True)
    fs = [f for f in sorted(glob.glob(str(R / "oldfield_scores" / f"{YEAR}_*.parquet"))) if ".tmp" not in Path(f).name]
    if not fs:
        raise SystemExit(f"no score shards in {R / 'oldfield_scores'}: run scoring/score_oldfields.py {YEAR} first")
    cols = ["pid", "bioregion_id", f"dor_{SCOPE}", f"lo_{SCOPE}", f"hi_{SCOPE}", f"cindex_{SCOPE}"]
    s = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)
    s.columns = ["pid", "bio_score", "dor", "lo", "hi", "index"]
    assert not s.pid.duplicated().any()
    d = d.merge(s, on="pid", how="left")
    # same population as numbers/headline_numbers.py: every domain pixel has a score row with the same bioregion
    miss = int(d.bio_score.isna().sum())
    assert miss == 0, f"{miss:,} domain pixels have no {YEAR} score row"
    nbio = int((d.bio_score != d.bioregion_id).sum())
    assert nbio == 0, f"{nbio:,} pixels have a different bioregion in the score shards"
    d = d.drop(columns="bio_score")
    thr = json.loads((R / f"oldfield_scores_thresholds_{YEAR}.json").read_text())
    d["thr"] = d.bioregion_id.map(lambda b: thr.get(str(int(b)), {}).get(SCOPE, np.nan)).astype(float)
    d["cls"] = classify(d.lo.to_numpy(float), d.hi.to_numpy(float), d.thr.to_numpy(float))
    d["reported"] = ~d.bioregion_id.isin(list(scorer.SKIP))
    g = d.traj_class.astype(int).map(GROUPS)
    g[d.traj_class.isin([1, 2, 3]) & (d.niaps == 1)] = "invaded candidate"
    d["group"] = g
    with rasterio.open(GRID) as ds:
        tf, W, H = ds.transform, ds.width, ds.height
    # the re-extracted northern Limpopo pixels lie north of the grid's top edge: extend the
    # grid northwards by whole rows, keeping the pixel alignment
    extra = max(0, int(np.ceil((d.lat.max() - tf.f) / -tf.e)))
    if extra:
        tf = rasterio.Affine(tf.a, tf.b, tf.c, tf.d, tf.e, tf.f - extra * tf.e)
        H += extra
        print(f"grid extended north by {extra} rows to {tf.f:.6f}", flush=True)
    d["col"] = np.floor((d.lon.to_numpy() - tf.c) / tf.a).astype(np.int64)
    d["row"] = np.floor((d.lat.to_numpy() - tf.f) / tf.e).astype(np.int64)
    assert d.col.between(0, W - 1).all() and d.row.between(0, H - 1).all()
    assert not (d.row * W + d.col).duplicated().any(), "two pixels fall in one grid cell"
    print(f"scores joined ({time.time() - t:.0f}s)", flush=True)
    return d, tf, W, H


def encode(v, scale, dtype, nodata, name):
    """Real values -> stored integers; fails if a finite value does not fit the encoding (no silent clipping)."""
    lo, hi = RANGE[dtype]
    v = np.asarray(v, np.float64)
    ok = np.isfinite(v)
    q = np.rint(np.where(ok, v / scale, 0))
    bad = ok & ((q < lo) | (q > hi))
    if bad.any():
        raise SystemExit(f"{name}: {bad.sum():,} values outside the {dtype} range at scale {scale} "
                         f"(min {np.nanmin(v[ok]):.4g}, max {np.nanmax(v[ok]):.4g}); widen the encoding")
    st = q.astype(dtype)
    st[~ok] = nodata
    return st


def bands(d):
    """Stored arrays per file, in band order."""
    cond_ok = d.reported.to_numpy() & (d.cls != "no_data").to_numpy()
    mask = lambda x: np.where(cond_ok, x, np.nan)                                  # noqa: E731
    real = {
        f"condition_{YEAR}": [mask(d.dor), mask(d.lo), mask(d.hi), mask(d.thr), mask(d["index"])],
        f"classes_{YEAR}": [np.where(cond_ok, d.cls.map(CLASS_CODES).astype(float), np.nan),
                            d.group.map(GROUP_CODES).astype(float).to_numpy(), d.traj_class.astype(float).to_numpy()],
        "trends_2000_2022": [d.gpp_slope.to_numpy(float), d.svh_slope.to_numpy(float), d.gpp_p.to_numpy(float),
                             d.svh_p.to_numpy(float)],
    }
    out = {}
    for f, (dt, nod, _, spec) in FILES.items():
        out[f] = [encode(v, sc, dt, nod, f"{f}/{n}") for v, (n, sc, _) in zip(real[f], spec)]
    return out, real


def write_tmp(path, f, rows, cols, arrs, tf, W, H):
    dt, nod, _, spec = FILES[f]
    keep = np.zeros(len(rows), bool)
    for a in arrs:
        keep |= a != nod
    rows, cols, arrs = rows[keep], cols[keep], [a[keep] for a in arrs]
    key = (rows // B) * ((W + B - 1) // B) + cols // B
    o = np.argsort(key, kind="stable")
    key, r, c, arrs = key[o], rows[o], cols[o], [a[o] for a in arrs]
    cuts = np.flatnonzero(np.diff(key)) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, len(key)]
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=len(spec), dtype=dt, crs="EPSG:4326",
                       transform=tf, nodata=nod, tiled=True, blockxsize=B, blockysize=B, compress="DEFLATE",
                       interleave="pixel", SPARSE_OK="TRUE", BIGTIFF="YES") as dst:
        for a, b in zip(starts, ends):
            r0, c0 = int(r[a] // B) * B, int(c[a] // B) * B
            blk = np.full((len(spec), min(B, H - r0), min(B, W - c0)), nod, dt)
            for i, s in enumerate(arrs):
                blk[i, r[a:b] - r0, c[a:b] - c0] = s[a:b]
            dst.write(blk, window=Window(c0, r0, blk.shape[2], blk.shape[1]))
        for i, (name, sc, desc) in enumerate(spec, 1):
            dst.set_band_description(i, name)
            dst.update_tags(i, name=name, scale=str(sc), offset="0", description=desc)
        dst.scales = tuple(s[1] for s in spec)
        dst.offsets = (0.0,) * len(spec)
        dst.update_tags(source="RECOVER workflow/maps/export_layers.py", year=str(YEAR), scope=SCOPE,
                        config=scorer.CONFIG, encoding="real = stored * scale")
    return keep.sum(), len(starts)


def to_cog(tmp, out, f):
    rasterio.shutil.copy(tmp, out, driver="COG", COMPRESS="ZSTD", LEVEL=9, PREDICTOR="YES", BLOCKSIZE=B,
                         OVERVIEWS="AUTO", OVERVIEW_RESAMPLING="MODE" if FILES[f][2] == "MODE" else "AVERAGE",
                         SPARSE_OK="TRUE", NUM_THREADS="ALL_CPUS", BIGTIFF="IF_SAFER")


def raster_counts(path, rows, cols):
    """Read the written classes COG block by block (the blocks that hold domain pixels) and return the count table
    [condition_class 0-3, trajectory_group 0-6] of the cells with any band set, and their number."""
    tab = np.zeros((4, 7), np.int64)
    blocks = np.unique((rows // B) * 100000 + cols // B)
    nset = 0
    with rasterio.open(path) as ds:
        for k in blocks:
            r0, c0 = int(k // 100000) * B, int(k % 100000) * B
            w = Window(c0, r0, min(B, ds.width - c0), min(B, ds.height - r0))
            a = ds.read([1, 2], window=w)
            any_set = (a[0] != 0) | (a[1] != 0)
            nset += int(any_set.sum())
            np.add.at(tab, (a[0][any_set], a[1][any_set]), 1)
    return tab, nset


def check_shares(tab, pos_cls):
    """Class shares and areas per group from the written raster vs results/headline_numbers.json (bio, 2022)."""
    ref = json.loads((R / "headline_numbers.json").read_text())[SCOPE]
    ic, ig = np.nonzero(tab)
    cl = np.repeat(ic, tab[ic, ig])
    gr = np.repeat(ig, tab[ic, ig])
    inv = {v: k for k, v in CLASS_CODES.items()}
    worst = 0.0

    def cmp(label, sel, want):
        nonlocal worst
        c = cl[sel & (cl != 0)]
        got = {inv[k]: round(float((c == k).mean()), 4) for k in (1, 2, 3)} | {"area_kha": round(len(c) * HA / 1e3, 1)}
        diff = max(abs(got[k] - want[k]) for k in ("good", "indistinguishable", "poor"))
        worst = max(worst, diff, abs(got["area_kha"] - want["area_kha"]) / max(want["area_kha"], 1))
        print(f"  {label:20s} got {got}  paper {want}  max share diff {diff:.4f}")

    print("class shares vs headline_numbers.json:")
    cmp("all", np.ones(len(cl), bool), ref[f"all_{YEAR}"])
    for g, k in GROUP_CODES.items():
        cmp(g, gr == k, ref[f"groups_{YEAR}"][g])
    # the paper's positive-trend land is groups 1-3 with NIAPS == 0, so it leaves out the positive-trend pixels outside
    # the NIAPS raster (NIAPS missing), which the groups keep; compare it on the in-memory classes with that rule
    cl, gr = pos_cls, np.ones(len(pos_cls), bool)
    cmp("positive-trend land", gr, ref[f"groups_{YEAR}"]["positive-trend land"])
    return worst


def roundtrip(f, rows, cols, arrs, real):
    rng = np.random.default_rng(0)
    dt, nod, _, spec = FILES[f]
    has = np.zeros(len(rows), bool)
    for a in arrs:
        has |= a != nod
    sel = rng.choice(np.flatnonzero(has), 5000, replace=False)
    worst = 0.0
    with rasterio.open(OUT / f"{f}.tif") as ds:
        got = np.stack([ds.read(window=Window(int(cols[k]), int(rows[k]), 1, 1))[:, 0, 0] for k in sel], 1)
    for i, (name, sc, _) in enumerate(spec):
        exp = arrs[i][sel]
        assert (got[i] == exp).all(), f"{f}/{name}: stored values differ after the COG copy"
        v = real[i][sel]
        ok = np.isfinite(v)
        err = np.abs(got[i][ok] * sc - v[ok]).max() if ok.any() else 0.0
        worst = max(worst, err / sc)
        print(f"  {f}/{name}: max abs error {err:.3g} (half step {sc / 2:.3g})")
    return worst


def readme(summary, worst_share, n_pos_nan):
    L = ["# Final 2022 condition and trajectory layers (South Africa, old fields)", "",
         f"Written by `workflow/maps/export_layers.py` (scoring configuration `{scorer.CONFIG}`, reported scope `{SCOPE}`).",
         "Cloud-Optimised GeoTIFFs, EPSG:4326, 0.000269493 deg (~30 m), grid of `trajectory_classification_30m.tif`, "
         "ZSTD + predictor, 512 x 512 tiles, internal overviews.", "",
         "Pixels: 30 m old-field pixels (cultivated on the 1960s maps, natural in SANLC 1990, MMU 3.6 ha) with SANLC 2022 "
         "class 1 or 2 and a GPP/SVH trajectory, that is, the domain of the article's condition and trajectory numbers. Condition bands are nodata in "
         f"the bioregions that are not reported ({', '.join(map(str, sorted(scorer.SKIP)))}) and where no class could be "
         "fitted. Trajectory bands cover the whole domain.", "",
         "Decode: real value = stored value x scale (offset 0). The band scales are stored in the GeoTIFF metadata. "
         "QGIS and R (terra) apply them on load, so do not multiply again; rasterio returns the stored integers "
         "(mask nodata, then multiply band b by src.scales[b - 1]); Earth Engine ignores them, so `gee_snippet.js` and the explorer app `gee_load.js` apply them.", ""]
    for f, (dt, nod, pyr, spec) in FILES.items():
        s = summary[f]
        L += [f"## {f}.tif", "", f"{dt}, nodata {nod}, {s['pixels']:,} pixels with data, {s['MB']:.1f} MB. "
              f"Earth Engine pyramiding policy: **{pyr}**.", "", "| band | name | scale | meaning |", "|---|---|---|---|"]
        L += [f"| b{i} | {n} | {sc:g} | {desc} |" for i, (n, sc, desc) in enumerate(spec, 1)]
        L.append("")
    L += ["## Upload to Earth Engine", "",
          "1. Code Editor > Assets > NEW > Image upload (GeoTIFF). Select one file per asset.",
          "2. Asset ID, e.g. `projects/<your-project>/assets/recover/condition_2022`.",
          "3. Advanced options: set the pyramiding policy given above (MODE for `classes_2022`, MEAN for the others) "
          "and leave the no-data value to the file's own (or set it to the value above).",
          "4. Earth Engine names the bands b1, b2, ...; `gee_snippet.js` renames and scales them.", "",
          "Command line alternative (files must be in Cloud Storage first):", "", "```",
          "earthengine upload image --asset_id=projects/<p>/assets/recover/classes_2022 \\",
          "  --pyramiding_policy=MODE --nodata_value=0 gs://<bucket>/classes_2022.tif", "```", "",
          f"Check: class shares recomputed from `classes_2022` match `results/headline_numbers.json` "
          f"(largest difference {worst_share:.4f}).", "",
          "Licence: the layers are released under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/; "
          "`LICENSE-LAYERS` in the repository root). Credit the authors and cite the article.", "",
          "Positive-trend land, as the article reports it, is `trajectory_group` 1-3 on pixels with NIAPS = 0. "
          f"Groups 1-3 also hold {n_pos_nan:,} pixels outside the NIAPS raster (NIAPS = -1), which the article's "
          "positive-trend total leaves out. A decline (group 6) is a statistical decrease, not degradation.", ""]
    (OUT / "README.md").write_text("\n".join(L), encoding="utf-8")


def gee_js():
    L = ["// Load the RECOVER 2022 layers after upload; set ROOT to your asset folder.",
         "var ROOT = 'projects/<your-project>/assets/recover/';", ""]
    for f, (dt, nod, pyr, spec) in FILES.items():
        v = f.replace("-", "_")
        names = ", ".join(f"'{n}'" for n, _, _ in spec)
        scales = ", ".join(f"{sc:g}" for _, sc, _ in spec)
        L += [f"var {v} = ee.Image(ROOT + '{f}').rename([{names}])"
              + ("" if pyr == "MODE" else f"\n    .multiply(ee.Image.constant([{scales}])).rename([{names}])") + ";"]
    L += ["", "var classVis = {bands: ['condition_class'], min: 1, max: 3, palette: ['0F4D3A', 'BDBDBD', 'C2802B']};",
          f"Map.addLayer(classes_{YEAR}, classVis, 'Condition class {YEAR}');",
          "// DoR rescaled to 0-1 for display (Supplementary Note S3); compare classes, not DoR values, between bioregions.",
          f"Map.addLayer(condition_{YEAR}.select('condition_index'), {{min: 0.1, max: 0.9, palette: ['C2802B', 'F5F5F5', '0F4D3A']}}, "
          f"'DoR {YEAR} (rescaled)', false);", "Map.setCenter(24.5, -31.5, 6);", ""]
    (OUT / "gee_snippet.js").write_text("\n".join(L), encoding="utf-8")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    d, tf, W, H = load()
    enc, real = bands(d)
    rows, cols = d.row.to_numpy(), d.col.to_numpy()
    summary = {}
    for f in FILES:
        t = time.time()
        tmp, out = TMP / f"{f}.tif", OUT / f"{f}.tif"
        n, nb = write_tmp(tmp, f, rows, cols, enc[f], tf, W, H)
        to_cog(tmp, out, f)
        tmp.unlink()
        summary[f] = {"pixels": int(n), "blocks": int(nb), "MB": out.stat().st_size / 1e6}
        print(f"{f}: {n:,} px, {nb:,} blocks, {summary[f]['MB']:.1f} MB ({time.time() - t:.0f}s)", flush=True)
    shutil.rmtree(TMP)
    print("round trip (5,000 pixels per file):")
    worst_rt = max(roundtrip(f, rows, cols, enc[f], real[f]) for f in FILES)
    t = time.time()
    tab, nset = raster_counts(OUT / f"classes_{YEAR}.tif", rows, cols)
    exp = int(((enc[f"classes_{YEAR}"][0] != 0) | (enc[f"classes_{YEAR}"][1] != 0)).sum())
    print(f"raster read-back: {nset:,} set cells, expected {exp:,} ({time.time() - t:.0f}s)")
    assert nset == exp, "the classes raster holds cells outside the domain or misses domain cells"
    pos = (d.traj_class.isin([1, 2, 3]) & (d.niaps == 0)).to_numpy()
    worst_share = check_shares(tab, enc[f"classes_{YEAR}"][0][pos])
    n_pos_nan = int((d.traj_class.isin([1, 2, 3]) & (d.niaps == -1)).sum())   # NIAPS -1 = outside the raster
    assert worst_share < 0.002, f"class shares differ from headline_numbers.json by {worst_share:.4f}"
    assert worst_rt <= 0.5 + 1e-6, "round-trip error above half a quantisation step"
    (OUT / "checks.json").write_text(json.dumps({"max_share_or_rel_area_diff": worst_share,
                                                 "max_roundtrip_error_in_steps": worst_rt, "cells_set": nset,
                                                 "files": summary}, indent=1))
    readme(summary, worst_share, n_pos_nan)           # written only after every check passed
    gee_js()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
