"""compare/common.py -- shared plumbing for the NINA-condition-pipeline vs
existing-RECOVER-pipeline comparison (see COMPARE_TASK.md).

Centralises:
  * paths to every new-method output (some exist now -- trajectory.parquet,
    trajectory_pixels.parquet, naturalness_axes.json -- some land only after
    04_condition.py finishes -- condition.parquet, pixel_condition.parquet,
    threshold.json, the rasters, the gpkg);
  * `poly_id` -> `stand_id` normalisation (`poly_id` is `"<layer>:<id>"`,
    e.g. `"sa_stands:unlab_00280"`; every other table -- sa_stands.gpkg,
    stand_pixelid_mapping.parquet -- uses the bare id);
  * the existing-method baseline join (lat/lon, NOT pixel_id -- see
    baseline_existing_README.md and CHANGES_SA.md §1);
  * the existing-point -> new-10m-pixel nearest-neighbour match used by both
    the trajectory comparison (analysis 3, runs now) and the pixel-level DoR
    comparison (analysis 1, runs once pixel_condition.parquet exists). Built
    once, cached to compare/existing_new_pixel_match.parquet, because it only
    depends on pixel_sites/pixel_polygons (fixed since stage B) and the
    baseline join (fixed since the baseline agent finished) -- not on
    04_condition.py at all.

Run standalone to (re)build the cache:
    python compare/common.py --build-pixel-match
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # condition_sa/
COMPARE = ROOT / "compare"
FIGURES = COMPARE / "figures"
OUT_DATA = ROOT / "outputs" / "data"
OUT_TIF = ROOT / "outputs" / "tif"
DATA = ROOT / "data"

# ---- new method -------------------------------------------------------
# Exist now (produced by 03_trajectory.py and earlier stages):
TRAJECTORY = OUT_DATA / "trajectory.parquet"
TRAJECTORY_PIXELS = OUT_DATA / "trajectory_pixels.parquet"
NATURALNESS_AXES = OUT_DATA / "naturalness_axes.json"
POLYGONS = OUT_DATA / "polygons.parquet"
POLYGONS_GEO = OUT_DATA / "polygons_geo.parquet"
PIXEL_POLYGONS = OUT_DATA / "pixel_polygons.parquet"      # pixel<->stand membership
PIXEL_ROLES = OUT_DATA / "pixel_roles.parquet"             # pixel_id -> role (good/bad/unlabelled/conflict)
PIXEL_SITES = OUT_DATA / "pixel_sites.parquet"              # pixel_id -> UTM35S x,y

# Land once 04_condition.py (currently re-running) finishes:
CONDITION = OUT_DATA / "condition.parquet"                 # per stand-year
PIXEL_CONDITION = OUT_DATA / "pixel_condition.parquet"      # per pixel-year: dor_local/dor_global, m_good_*, m_bad, label_age
THRESHOLD_JSON = OUT_DATA / "threshold.json"
WHITENER_JSON = OUT_DATA / "whitener.json"
CONDITION_COMBINED = OUT_DATA / "condition_combined.csv"
GPKG = ROOT / "outputs" / "condition_results.gpkg"

# ---- existing method ----------------------------------------------------
BASELINE_EXISTING = COMPARE / "baseline_existing.parquet"
STAND_MAPPING = DATA / "stand_pixelid_mapping.parquet"      # unlabelled-stand -> existing 30 m point
SA_STANDS_GPKG = DATA / "sa_stands.gpkg"
REF_SAMPLES_GLOB = str((ROOT.parent / "data" / "ref_samples_eco*.parquet"))

PIXEL_MATCH = COMPARE / "existing_new_pixel_match.parquet"
PIXEL_MATCH_NEIGHBOURS = COMPARE / "existing_new_pixel_match_neighbours.parquet"

WORKING_CRS = 32735   # UTM 35S -- matches pipeline WORKING_CRS (CHANGES_SA.md)
LATLON_CRS = 4326
K_NEIGHBOURS_3X3 = 9  # for the "3x3 mean" pixel-sampling option (analysis 1)


def require(path: Path, hint: str = "") -> Path:
    if not path.exists():
        raise SystemExit(
            f"missing {path}\n"
            f"  {hint or 'this output has not landed yet -- see COMPARE_TASK.md timing note'}"
        )
    return path


def condition_outputs_ready() -> bool:
    return CONDITION.exists() and PIXEL_CONDITION.exists()


def strip_layer_prefix(poly_id: pd.Series) -> pd.Series:
    """`poly_id` "<layer>:<id>" -> bare `<id>` ("sa_stands:unlab_00280" ->
    "unlab_00280"), matching sa_stands.gpkg's `stand_id` and
    stand_pixelid_mapping.parquet's `stand_id`."""
    return poly_id.astype(str).str.split(":", n=1).str[-1]


# ---------------------------------------------------------------------------
# existing-method baseline, joined into the unlabelled (abandoned-field) stands
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_baseline_with_mapping() -> pd.DataFrame:
    """Every existing-method point that falls inside an *unlabelled*
    (abandoned-field) stand, with the stand's bare `stand_id` and every
    baseline_existing.parquet column attached.

    Joined on rounded (lat, lon) to 5 decimals (~1 m), NOT `pixel_id`:
    baseline_existing_README.md documents `pixel_id` reused across source
    files even within this 73,483-row AOI table (7,219 values repeat), and
    stand_pixelid_mapping.parquet was itself built keyed on
    (stand_id, latitude, longitude) -- lat/lon is its true join key.
    Verified 1:1, zero collisions, 100% match (see build_pixel_match.py dev
    notes / this module's own assertion below).
    """
    m = pd.read_parquet(require(STAND_MAPPING)).rename(
        columns={"pixel_id": "pixel_id_existing"})
    b = pd.read_parquet(require(BASELINE_EXISTING))
    m = m.assign(lat_r=m["latitude"].round(5), lon_r=m["longitude"].round(5))
    b = b.assign(lat_r=b["latitude"].round(5), lon_r=b["longitude"].round(5))
    dup = b.duplicated(["lat_r", "lon_r"]).sum()
    if dup:
        raise SystemExit(
            f"baseline_existing.parquet has {dup} rows sharing a rounded "
            "lat/lon -- the lat/lon join key assumption broke, investigate "
            "before trusting any downstream join")
    out = m.merge(b.drop(columns=["latitude", "longitude"]),
                  on=["lat_r", "lon_r"], how="left")
    miss = int(out["pixel_id"].isna().sum())
    if miss:
        print(f"  ! {miss}/{len(out)} mapping rows did not rejoin "
              "baseline_existing on lat/lon (unexpected)")
    return out.drop(columns=["lat_r", "lon_r"])


# ---------------------------------------------------------------------------
# existing-point -> new-10m-pixel nearest match
# ---------------------------------------------------------------------------

def build_pixel_match(force: bool = False) -> pd.DataFrame:
    """For every existing baseline point inside an unlabelled stand, the
    nearest new 10 m pixel belonging to THAT SAME stand (restricted by
    pixel_polygons.parquet membership, not just nearest-of-anything -- two
    stands can sit metres apart).

    Returns the flat "nearest" table (one row per existing point) and, as a
    side effect, writes the long "neighbours" table (`K_NEIGHBOURS_3X3`
    nearest new pixels per existing point, for the "3x3 mean" pixel-sampling
    option analysis 1 asks for). Both cached to disk since they depend only on
    pixel geometry that has not changed since stage B (02_extract_embeddings.py
    / 02b_membership.py), not on 04_condition.py.
    """
    if PIXEL_MATCH.exists() and PIXEL_MATCH_NEIGHBOURS.exists() and not force:
        return pd.read_parquet(PIXEL_MATCH)

    import pyproj
    from scipy.spatial import cKDTree

    print("build_pixel_match: no cache found (or --force) -- building now "
          "(one-off; cached after)")
    base = load_baseline_with_mapping()
    mem = pd.read_parquet(require(PIXEL_POLYGONS))
    mem = mem.assign(stand_id=strip_layer_prefix(mem["poly_id"]))
    sites = pd.read_parquet(require(PIXEL_SITES)).set_index("pixel_id")[["x", "y"]]

    unlab_ids = set(base["stand_id"].unique())
    mem = mem[mem["stand_id"].isin(unlab_ids)].merge(
        sites, left_on="pixel_id", right_index=True, how="left")
    mem = mem.dropna(subset=["x", "y"])

    transformer = pyproj.Transformer.from_crs(LATLON_CRS, WORKING_CRS, always_xy=True)
    bx, by = transformer.transform(base["longitude"].to_numpy(),
                                    base["latitude"].to_numpy())
    base = base.assign(x=bx, y=by)

    nearest_rows, neigh_rows = [], []
    n_no_pixels = 0
    for stand_id, grp in base.groupby("stand_id", sort=False):
        px = mem[mem["stand_id"] == stand_id]
        if px.empty:
            n_no_pixels += len(grp)
            continue
        tree = cKDTree(px[["x", "y"]].to_numpy())
        k = min(K_NEIGHBOURS_3X3, len(px))
        dist, idx = tree.query(grp[["x", "y"]].to_numpy(), k=k)
        if k == 1:  # cKDTree drops the k-axis when k==1
            dist, idx = dist[:, None], idx[:, None]
        pix_ids = px["pixel_id"].to_numpy()
        nearest_rows.append(pd.DataFrame({
            "stand_id": stand_id,
            "pixel_id_existing": grp["pixel_id_existing"].to_numpy(),
            "latitude": grp["latitude"].to_numpy(),
            "longitude": grp["longitude"].to_numpy(),
            "nearest_pixel_id": pix_ids[idx[:, 0]],
            "nearest_dist_m": dist[:, 0],
            "n_candidate_pixels": len(px),
        }))
        for rank in range(k):
            neigh_rows.append(pd.DataFrame({
                "stand_id": stand_id,
                "pixel_id_existing": grp["pixel_id_existing"].to_numpy(),
                "rank": rank,
                "neighbour_pixel_id": pix_ids[idx[:, rank]],
                "neighbour_dist_m": dist[:, rank],
            }))

    if n_no_pixels:
        print(f"  ! {n_no_pixels} existing points sit inside a stand with no "
              "membership pixels (e.g. entirely edge-excluded) -- dropped")

    nearest = pd.concat(nearest_rows, ignore_index=True)
    neighbours = pd.concat(neigh_rows, ignore_index=True)
    nearest.to_parquet(PIXEL_MATCH, index=False)
    neighbours.to_parquet(PIXEL_MATCH_NEIGHBOURS, index=False)
    print(f"  -> {PIXEL_MATCH.name} ({len(nearest):,} rows), "
          f"{PIXEL_MATCH_NEIGHBOURS.name} ({len(neighbours):,} rows)")
    print(f"  nearest_dist_m: median {nearest['nearest_dist_m'].median():.2f} m, "
          f"p90 {nearest['nearest_dist_m'].quantile(0.9):.2f} m, "
          f"max {nearest['nearest_dist_m'].max():.2f} m")
    return nearest


def load_pixel_match_3x3_mean(value_table: pd.DataFrame, value_col: str,
                              pixel_id_col: str = "pixel_id") -> pd.Series:
    """Mean of `value_col` over the up-to-9 nearest new pixels of each existing
    point, indexed by `pixel_id_existing` (the "3x3 mean" sampling option).
    CAVEAT (unused by any script as of writing -- 01_pixel_correlation.py's
    mean3x3 branch reimplements this inline with the safe compound key
    instead): `pixel_id_existing` alone collides across ~3,600 (stand,point)
    pairs (baseline_existing_README.md) -- group by ["stand_id",
    "pixel_id_existing"] instead if this helper is ever wired up for real."""
    neigh = pd.read_parquet(require(
        PIXEL_MATCH_NEIGHBOURS, "run build_pixel_match() first"))
    v = value_table[[pixel_id_col, value_col]].rename(
        columns={pixel_id_col: "neighbour_pixel_id"})
    m = neigh.merge(v, on="neighbour_pixel_id", how="left")
    return m.groupby("pixel_id_existing")[value_col].mean()


# ---------------------------------------------------------------------------
# small shared helpers for analyses 1/2/4/5 (used once condition() outputs land)
# ---------------------------------------------------------------------------

def corr_report(x, y, label: str) -> dict:
    """Spearman + Pearson on the finite pairs of (x, y); prints and returns both."""
    from scipy import stats
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3:
        print(f"  {label}: n={n}, too few to correlate")
        return {"n": n}
    sr, sp = stats.spearmanr(x[ok], y[ok])
    pr, pp = stats.pearsonr(x[ok], y[ok])
    print(f"  {label}: n={n}  spearman r={sr:.3f} (p={sp:.2g})  "
          f"pearson r={pr:.3f} (p={pp:.2g})")
    return {"n": n, "spearman_r": float(sr), "spearman_p": float(sp),
            "pearson_r": float(pr), "pearson_p": float(pp)}


def scatter_hexbin(x, y, xlabel: str, ylabel: str, title: str, out_path: Path,
                   gridsize: int = 40):
    """One hexbin panel -- the shared plot style for analyses 1 and 2 (both are
    "existing continuous metric vs new continuous score" scatters with enough
    points that a scatter alone overplots)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    fig, ax = plt.subplots(figsize=(6, 5))
    hb = ax.hexbin(x[ok], y[ok], gridsize=gridsize, mincnt=1, cmap="viridis")
    fig.colorbar(hb, ax=ax, label="count")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def knn_morans_i(values: np.ndarray, x: np.ndarray, y: np.ndarray, k: int = 8):
    """Hand-rolled Moran's I on a k-nearest-neighbour row-standardised weight
    matrix (no esda/libpysal in this env). For a residual/disagreement field
    over stand centroids -- flags whether disagreement between the two
    methods is spatially clustered rather than idiosyncratic per stand.
    Returns (I, z_approx) -- z uses the standard-normal randomisation
    approximation, a reasonable approximation for n in the hundreds; treat as
    indicative, not a substitute for a permutation test.
    """
    from scipy.spatial import cKDTree
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    v, x, y = v[ok], np.asarray(x)[ok], np.asarray(y)[ok]
    n = len(v)
    if n < k + 2:
        return float("nan"), float("nan")
    tree = cKDTree(np.column_stack([x, y]))
    _, idx = tree.query(np.column_stack([x, y]), k=k + 1)  # incl. self at rank 0
    idx = idx[:, 1:]
    z = v - v.mean()
    w_sum = n * k
    num = n * np.sum(z[:, None] * z[idx])
    den = w_sum * np.sum(z ** 2)
    I = float(num / den) if den else float("nan")
    e_i = -1.0 / (n - 1)
    z_approx = float((I - e_i) / (1.0 / np.sqrt(w_sum))) if w_sum else float("nan")
    return I, z_approx


# ---------------------------------------------------------------------------
# reference-anchored trajectory (03b/03c) -- shared so 03c's null-calibrated
# gate reuses exactly the same reference series 03b built, not a re-derivation
# ---------------------------------------------------------------------------

AEF_YEARS = list(range(2017, 2026))
CYR = [f"c_{y}" for y in AEF_YEARS]
ANCHOR_EXCLUDE_KM = 3.0   # condition.refs.EXCLUDE_KM_DEFAULT
ANCHOR_N_DONORS = 32      # 04_condition.py --n-donors default (local scope)
ANCHOR_MAX_KM = 50.0      # 04_condition.py --max-km default

PIPELINE_SRC = ROOT / "pipeline" / "src"


@functools.lru_cache(maxsize=1)
def condition_trend():
    """The pipeline's own `condition.trend` module (read-only import, not
    reimplemented) -- inserts pipeline/src onto sys.path once and returns the
    four names 03b/03c need."""
    import sys
    sys.path.insert(0, str(PIPELINE_SRC))
    from condition import trend
    return trend


def stand_centroids() -> pd.DataFrame:
    """polygons.parquet + centroid (cx, cy, UTM 35S) from polygons_geo.parquet."""
    import geopandas as gpd
    polygons = pd.read_parquet(require(POLYGONS))
    geo = gpd.read_parquet(require(POLYGONS_GEO))[["poly_id", "geometry"]]
    cent = geo.geometry.centroid
    g = pd.DataFrame({"poly_id": geo["poly_id"], "cx": cent.x, "cy": cent.y})
    return polygons.merge(g, on="poly_id", how="left")


def global_reference() -> np.ndarray:
    """median c_year over ALL good-role pixels, that year -- shape (9,)."""
    import duckdb
    con = duckdb.connect()
    cols = ", ".join(f"median(c_{y}) as c_{y}" for y in AEF_YEARS)
    df = con.execute(f"""
        select {cols}
        from read_parquet('{TRAJECTORY_PIXELS.as_posix()}') t
        join read_parquet('{PIXEL_ROLES.as_posix()}') r using(pixel_id)
        where r.role = 'good'
    """).fetchdf()
    return df[CYR].to_numpy(dtype=np.float64)[0]


def local_neighbours(polygons: pd.DataFrame) -> dict[str, np.ndarray]:
    """poly_id -> up to ANCHOR_N_DONORS nearest good-stand poly_ids,
    ANCHOR_EXCLUDE_KM-ANCHOR_MAX_KM away (matches 04_condition.py's own
    `local`-scope defaults, so "local" means the same thing here as
    everywhere else in this codebase)."""
    from scipy.spatial import cKDTree
    good = polygons[polygons["ref_role"] == "good"].reset_index(drop=True)
    tree = cKDTree(good[["cx", "cy"]].to_numpy())
    k = min(len(good), 400)  # generous buffer; this AOI's good stands are dense
    pts = polygons[["cx", "cy"]].to_numpy()
    dist, idx = tree.query(pts, k=k)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    good_ids = good["poly_id"].to_numpy()
    out, n_short = {}, 0
    for row, poly_id in enumerate(polygons["poly_id"]):
        d, ix = dist[row], idx[row]
        keep = (d > ANCHOR_EXCLUDE_KM * 1000) & (d <= ANCHOR_MAX_KM * 1000)
        chosen = good_ids[ix[keep]][:ANCHOR_N_DONORS]
        if len(chosen) < ANCHOR_N_DONORS:
            n_short += 1
        out[poly_id] = chosen
    print(f"  local neighbour sets built for {len(out)} stands "
          f"({n_short} have fewer than {ANCHOR_N_DONORS} eligible good stands "
          f"within {ANCHOR_EXCLUDE_KM}-{ANCHOR_MAX_KM} km)")
    return out


def local_reference(polygons: pd.DataFrame, neighbours: dict) -> pd.DataFrame:
    """poly_id -> (9,) local reference series: pooled median, per year, over
    each stand's neighbour good stands' member good pixels."""
    import duckdb
    mem = pd.read_parquet(require(PIXEL_POLYGONS))
    good_stand_ids = set(polygons.loc[polygons["ref_role"] == "good", "poly_id"])
    good_mem = mem[mem["poly_id"].isin(good_stand_ids)].drop_duplicates("pixel_id")
    good_pixel_ids = good_mem["pixel_id"].unique()

    con = duckdb.connect()
    ids = ",".join(str(int(i)) for i in good_pixel_ids)
    px_c = con.execute(f"""
        select pixel_id, {", ".join(CYR)}
        from read_parquet('{TRAJECTORY_PIXELS.as_posix()}')
        where pixel_id in ({ids})
    """).fetchdf()
    px_c = px_c.merge(good_mem[["pixel_id", "poly_id"]], on="pixel_id", how="left")

    by_stand = {pid: g[CYR].to_numpy(dtype=np.float64)
               for pid, g in px_c.groupby("poly_id")}

    rows = []
    for poly_id, neigh in neighbours.items():
        arrs = [by_stand[n] for n in neigh if n in by_stand]
        if not arrs:
            rows.append({"poly_id": poly_id, **{c: np.nan for c in CYR}})
            continue
        pooled = np.concatenate(arrs, axis=0)
        med = np.nanmedian(pooled, axis=0)
        rows.append({"poly_id": poly_id, **dict(zip(CYR, med))})
    out = pd.DataFrame(rows)
    n_nodata = int(out[CYR[0]].isna().sum())
    if n_nodata:
        print(f"  ! {n_nodata} stands have NO local reference (no good "
              f"neighbour within {ANCHOR_MAX_KM} km) -- their local-anchored "
              "trajectory will be no_data")
    return out


def pixel_owner_stand() -> pd.DataFrame:
    """pixel_id -> one owning poly_id (first membership, arbitrary tie-break
    among overlapping stands -- same simplification 03_trajectory.py's own
    forest_type assignment uses; there is only one forest_type/layer in this
    AOI so the tie-break carries no consequence there, and here it only
    decides which stand's local-neighbour-set/block a shared pixel inherits)."""
    return pd.read_parquet(require(PIXEL_POLYGONS)).drop_duplicates("pixel_id")[
        ["pixel_id", "poly_id"]]


def fit_anchored(mat: np.ndarray, groups: np.ndarray):
    """z-score (by group) + Theil-Sen/Mann-Kendall on an already-anchored (raw
    - reference) matrix. Returns the feat DataFrame (sen_slope, mk_p, sd, ...)
    UNCLASSIFIED -- call `condition_trend().classify_trend(feat, gate=...)`
    yourself, so 03b (gate=None, p-value fallback) and 03c (gate=calibrated
    per block) can share this one fit."""
    trend = condition_trend()
    z = trend.zscore_by_group(mat, groups)
    return trend.theil_sen_mann_kendall(z)


def calibrate_and_classify_leave_block_out(feat: pd.DataFrame, pctl: float):
    """03c's natural-null gate, factored out for reuse: leave-block-out
    calibrate `condition.trend.calibrate_slope_gate` on `feat`'s `good`-role
    rows' `sen_slope`, then classify every row with its own block's gate.
    `feat` needs {ref_role|role}, block, sen_slope, mk_p, sd (i.e. already
    `fit_anchored()`'d, with block/role columns attached). Returns
    (labels aligned to feat.index, {block: (lo, hi)}, pooled (lo, hi))."""
    trend = condition_trend()
    role_col = "ref_role" if "ref_role" in feat.columns else "role"
    good = feat[feat[role_col] == "good"]
    pooled_gate = trend.calibrate_slope_gate(good["sen_slope"], pctl)
    gates = {}
    out = pd.Series(index=feat.index, dtype=object)
    for block, idx in feat.groupby("block", dropna=False).groups.items():
        left_out = good.loc[good["block"] != block, "sen_slope"]
        try:
            gate = trend.calibrate_slope_gate(left_out, pctl)
        except ValueError:
            gate = pooled_gate
        gates[str(block)] = gate
        out.loc[idx] = trend.classify_trend(
            feat.loc[idx], alpha=0.05, sd_stable=0.30, min_slope=0.0, gate=gate
        ).to_numpy()
    return out, gates, pooled_gate


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-pixel-match", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.build_pixel_match:
        build_pixel_match(force=args.force)
    else:
        print(__doc__)
