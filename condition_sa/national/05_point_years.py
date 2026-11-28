"""Condition (DoR) every year 2017-2025 and the anchored, gated trajectory, at the
points extracted by 04_extract_aef.py.

Per bioregion (the pilot's "type"):
  * whitener      : fitted ONCE on the bioregion's abandoned points, all years pooled
                    (pilot: once per type, on unlabelled pixels); scope-wide fallback
  * DoR per year  : 02_score_national.score_bioregion on that year's embeddings, pools
                    from the same year (k=25, local 1,920 natural points 3-50 km,
                    global natural cap 20k, converted cap 10k, 3 km exclusion)
  * threshold     : re-fitted EVERY year (Youden J, natural vs cropland, leave-50-km-
                    block-out). The pilot fitted it once, in 2022, and its verdicts then
                    drifted with the weather; per-year fitting is the fix it recommended.
  * trajectory    : naturalness axis (condition.axis.fit_axis on unwhitened good vs
                    converted embeddings, all years) -> per point-year projection ->
                    anchored to that year's natural median (global; and local = the same
                    local pool the DoR uses) -> z-score over the bioregion (pilot's
                    zscore_by_group) -> Theil-Sen + Mann-Kendall -> gate calibrated on the
                    natural points' anchored slopes at 2% per direction, leave-block-out
                    (compare/03c's natural-null gate) -> classify_trend.

Expert points (pid exp_*) are scored as role "probe": never in a pool or a fit.

Outputs (national/data/aef/<scope>/):
  point_year_scores.parquet   pid, year, dor_*, m_*, threshold_*, condition_*, nat_pctl_*
  point_trajectory.parquet    pid, anchor (global|local), sen_slope, mk_p, sd, trajectory
  meta.parquet                pid, role, bioregion_id, x, y, lon, lat, cultivated_test
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline" / "src"))
from condition import trend                                    # noqa: E402
from condition.axis import fit_axis, project                   # noqa: E402
from condition.score import calibrate_threshold_blocked        # noqa: E402
from condition.whiten import fit_whitener                      # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sn = _load("score_national", "02_score_national.py")
bp = _load("build_points", "01_build_points.py")

EMB = sn.EMB
YEARS = list(range(2017, 2026))
BLOCK_M = 50_000
GATE_PCTL = 2.0
MIN_GOOD, MIN_BAD = 100, 50


def load_meta(scope_dir: Path) -> pd.DataFrame:
    pts = pd.read_parquet(scope_dir / "points.parquet")
    nat = pd.read_parquet(HERE / "data" / "points.parquet",
                          columns=["point_id", "role", "bioregion_id", "x", "y",
                                   "cultivated_test", "source"])
    n = pts[pts["kind"] == "national"].copy()
    n["point_id"] = n["pid"].str[4:].astype(np.int64)
    n = n.merge(nat, on="point_id", how="left").drop(columns="point_id")
    e = pts[pts["kind"] == "expert"].copy()
    if len(e):
        e["role"] = "probe"
        e["bioregion_id"] = bp.sample(bp.RASTERS / "bioregions_30m.tif",
                                      e["lon"].to_numpy(), e["lat"].to_numpy())
        x, y = Transformer.from_crs("EPSG:4326", bp.ALBERS, always_xy=True).transform(
            e["lon"].to_numpy(), e["lat"].to_numpy())
        e["x"], e["y"] = np.asarray(x), np.asarray(y)
        e["cultivated_test"] = False
        e["source"] = "expert"
    m = pd.concat([n, e], ignore_index=True)
    m["block"] = (np.floor(m["x"] / BLOCK_M).astype(int).astype(str) + "_"
                  + np.floor(m["y"] / BLOCK_M).astype(int).astype(str))
    return m[["pid", "kind", "role", "bioregion_id", "x", "y", "lon", "lat",
              "cultivated_test", "source", "block"]]


def load_embeddings(scope_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(scope_dir / "20*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["point_id", "year"] + EMB) for f in files],
                   ignore_index=True).rename(columns={"point_id": "pid"})
    df = df[np.isfinite(df[EMB].to_numpy()).all(axis=1)]
    return df.drop_duplicates(["pid", "year"])


def local_pools(xy: np.ndarray, good_xy: np.ndarray) -> list[np.ndarray]:
    """Per point, indices (into good) of the local pool -- same rule as the DoR:
    the LOCAL_N nearest natural points beyond the tile exclusion radius, <= 50 km."""
    tree = cKDTree(good_xy)
    tx = np.floor(xy[:, 0] / sn.TILE_M).astype(np.int64)
    ty = np.floor(xy[:, 1] / sn.TILE_M).astype(np.int64)
    out = [None] * len(xy)
    for (a, b), ix in pd.Series(range(len(xy))).groupby([tx, ty]).groups.items():
        c = np.array([(a + 0.5) * sn.TILE_M, (b + 0.5) * sn.TILE_M])
        n_in = int(tree.query_ball_point(c, sn.R_EX, return_length=True))
        kk = min(len(good_xy), n_in + sn.LOCAL_N)
        d, j = tree.query(c, k=kk, distance_upper_bound=sn.MAX_LOCAL_M)
        d, j = np.atleast_1d(d), np.atleast_1d(j)
        loc = j[np.isfinite(d) & (d > sn.R_EX)]
        for i in ix:
            out[i] = loc
    return out


def trajectory(meta_b: pd.DataFrame, emb_b: pd.DataFrame) -> pd.DataFrame:
    good = emb_b[emb_b["role"] == "good"]
    bad = emb_b[emb_b["role"] == "bad"]
    w = fit_axis(good[EMB].to_numpy(), bad[EMB].to_numpy())
    emb_b = emb_b.assign(c=project(emb_b[EMB].to_numpy(), w))
    wide = emb_b.pivot_table(index="pid", columns="year", values="c").reindex(
        index=meta_b["pid"], columns=YEARS)
    mat = wide.to_numpy(float)                                   # (n, 9)
    is_good = (meta_b["role"] == "good").to_numpy()
    g_idx = np.flatnonzero(is_good)
    glob_ref = np.nanmedian(mat[g_idx], axis=0)
    pools = local_pools(meta_b[["x", "y"]].to_numpy(), meta_b[["x", "y"]].to_numpy()[g_idx])
    loc_ref = np.full_like(mat, np.nan)
    for i, p in enumerate(pools):
        if p is not None and len(p) >= sn.K:
            loc_ref[i] = np.nanmedian(mat[g_idx[p]], axis=0)
    rows = []
    for anchor, ref in (("global", glob_ref[None, :]), ("local", loc_ref)):
        z = trend.zscore_by_group(mat - ref, np.zeros(len(mat), dtype=int))
        feat = trend.theil_sen_mann_kendall(z)
        feat.index = meta_b.index
        feat["block"] = meta_b["block"].to_numpy()
        gslopes = feat.loc[is_good, "sen_slope"]
        if gslopes.notna().sum() < 100:          # calibrate_slope_gate needs >= 100 slopes
            continue
        pooled = trend.calibrate_slope_gate(gslopes, GATE_PCTL)
        lab = pd.Series("no_data", index=feat.index, dtype=object)
        for blk, idx in feat.groupby("block", dropna=False).groups.items():
            left = gslopes[feat.loc[is_good, "block"] != blk]
            gate = trend.calibrate_slope_gate(left, GATE_PCTL) if left.notna().sum() >= 100 else pooled
            lab.loc[idx] = trend.classify_trend(feat.loc[idx], gate=gate)
        out = feat[["sen_slope", "mk_p", "sd"]].copy()
        out["trajectory"] = lab
        out["anchor"] = anchor
        out["pid"] = meta_b["pid"].to_numpy()
        out["gate_lo"], out["gate_hi"] = pooled
        rows.append(out)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["thicket", "sample"], required=True)
    args = ap.parse_args()
    sdir = HERE / "data" / "aef" / args.scope
    meta = load_meta(sdir)
    emb = load_embeddings(sdir).merge(meta[["pid", "role", "bioregion_id"]], on="pid")
    print(f"{meta['pid'].nunique():,} points, {len(emb):,} point-years, "
          f"years {sorted(emb['year'].unique())}", flush=True)
    unl_all = emb.loc[emb["role"] == "unlabelled", EMB].to_numpy(np.float32)
    w_fallback = fit_whitener(unl_all, seed=sn.SEED)

    scores, trajs = [], []
    for b, mb in meta.groupby("bioregion_id"):
        nb_good = int((mb["role"] == "good").sum())
        nb_bad = int((mb["role"] == "bad").sum())
        if b <= 0 or nb_good < MIN_GOOD or nb_bad < MIN_BAD:
            continue
        eb = emb[emb["bioregion_id"] == b]
        unl = eb.loc[eb["role"] == "unlabelled", EMB].to_numpy(np.float32)
        W = fit_whitener(unl, seed=sn.SEED) if len(unl) >= sn.MIN_UNLAB_WHITEN else w_fallback
        for y in YEARS:
            ey = eb[eb["year"] == y]
            if ey.empty:
                continue
            df = mb.merge(ey[["pid"] + EMB], on="pid")
            df["point_id"] = df["pid"]
            sc = sn.score_bioregion(df.reset_index(drop=True), w_fallback,
                                    np.random.default_rng(sn.SEED), whitener=W)
            if sc.empty:
                continue
            sc = sc.rename(columns={"point_id": "pid"})
            sc["year"] = y
            scores.append(sc)
        mb2 = mb.reset_index(drop=True)
        if ((eb["role"] == "good").sum() >= MIN_GOOD and (eb["role"] == "bad").sum() >= MIN_BAD
                and eb["year"].nunique() >= 6):         # trend.MIN_VALID_YEARS
            trajs.append(trajectory(mb2, eb.merge(mb2[["pid"]], on="pid")))
        print(f"bio {b}: {len(mb):,} points ({int((mb.role == 'probe').sum()):,} expert, "
              f"{int((mb.role == 'unlabelled').sum()):,} abandoned)", flush=True)
    s = pd.concat(scores, ignore_index=True)
    s = s.merge(meta[["pid", "block"]], on="pid", how="left")
    s["label"] = np.where(s["role"] == "good", "good",
                          np.where(s["cultivated_test"].astype(bool), "bad", "none"))

    # Threshold re-fitted per (bioregion, year); natural percentile per (bioregion, year).
    for scope in ("local", "global"):
        col = f"dor_{scope}"
        s[f"threshold_{scope}"] = np.nan
        s[f"nat_pctl_{scope}"] = np.nan
        for (b, y), d in s.groupby(["bioregion_id", "year"]):
            fin = d[col].notna()
            lb = d["label"]
            if ((lb == "good") & fin).sum() >= 30 and ((lb == "bad") & fin).sum() >= 30:
                fit = calibrate_threshold_blocked(d[col], lb, d["block"])
                s.loc[d.index, f"threshold_{scope}"] = d["block"].map(fit["by_block"]).fillna(fit["threshold"])
            ref = np.sort(d.loc[(lb == "good") & fin, col].to_numpy())
            if len(ref) >= 30:
                v = d[col].to_numpy()
                pct = 100.0 * np.searchsorted(ref, v, side="right") / len(ref)
                s.loc[d.index, f"nat_pctl_{scope}"] = np.where(np.isfinite(v), pct, np.nan)
        dc, tc = s[col].to_numpy(), s[f"threshold_{scope}"].to_numpy()
        s[f"condition_{scope}"] = np.where(~np.isfinite(dc) | ~np.isfinite(tc), "no_data",
                                           np.where(dc >= tc, "good_condition", "poor_condition"))
    s.drop(columns="label").to_parquet(sdir / "point_year_scores.parquet", index=False)
    (pd.concat(trajs, ignore_index=True) if trajs else pd.DataFrame()).to_parquet(sdir / "point_trajectory.parquet", index=False)
    meta.to_parquet(sdir / "meta.parquet", index=False)
    print(f"wrote point_year_scores ({len(s):,}) + point_trajectory + meta to {sdir}")


if __name__ == "__main__":
    main()
