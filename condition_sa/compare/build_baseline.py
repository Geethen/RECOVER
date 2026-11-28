"""
Build condition_sa/compare/baseline_existing.parquet
One row per unique recovering 30m pixel in the pilot AOI
(lat -32.5..-32.0, lon 28.5..29.0, dominant bioregion_id 30), joining together
the outputs of the existing (pre-condition_sa) RECOVER pipeline for later
comparison against a new method.

Does NOT modify any existing file; only reads from ../../data and writes into
condition_sa/compare/.
"""
import json
import numpy as np
import pandas as pd
import duckdb
import rasterio
from sklearn.neighbors import BallTree

BASE_DIR = r"C:\Users\geethen.singh\projects\postdoc2\code"
DATA_DIR = BASE_DIR + r"\data"
OUT_DIR = BASE_DIR + r"\condition_sa\compare"

LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = -32.5, -32.0, 28.5, 29.0
EARTH_R_M = 6371000.0
NEAREST_TOL_M = 20.0

con = duckdb.connect()

def aoi_where(latcol="latitude", loncol="longitude"):
    return f"{latcol} BETWEEN {LAT_MIN} AND {LAT_MAX} AND {loncol} BETWEEN {LON_MIN} AND {LON_MAX}"

RECOVERY_COLS = [
    "pixel_id", "latitude", "longitude", "bioregion_id", "eco_id", "sanlc_2022",
    "gpp_slope", "svh_slope", "a_gpp_pctl", "a_svh_pctl", "b_gpp_pctl", "b_svh_pctl",
    "b_gpp_ratio", "b_svh_ratio", "c_eco_sim", "c_eco_pctl", "c_local_sim",
    "c_local_pctl", "composite_gpp", "composite_svh", "recovery_score", "niaps",
]

print("=" * 70)
print("STEP 1: load recovery_scores_bio30 + recovery_scores_eco*  in AOI")
print("=" * 70)

# bio30 has no bioregion_id issue (bioregion_id always 30 in this file); it lacks
# nothing -- all RECOVERY_COLS present.
bio30 = con.execute(f"""
    SELECT {", ".join(RECOVERY_COLS)}
    FROM '{DATA_DIR}\\recovery_scores_bio30.parquet'
    WHERE {aoi_where()}
""").df()
bio30["source_file"] = "recovery_scores_bio30"
print(f"  bio30 AOI rows: {len(bio30):,}")

# Scan every recovery_scores_eco*.parquet for AOI overlap (eco files have no
# bioregion_id column -> add as NULL to match schema).
eco_files = con.execute(f"""
    SELECT file
    FROM glob('{DATA_DIR}\\recovery_scores_eco*.parquet')
""").df()["file"].tolist()

eco_frames = []
for f in eco_files:
    n = con.execute(f"SELECT count(*) FROM '{f}' WHERE {aoi_where()}").fetchone()[0]
    if n > 0:
        # recovery_scores_eco*.parquet DOES carry its own bioregion_id column
        # (confirmed by schema check) -- use it directly rather than nulling it.
        d = con.execute(f"""
            SELECT {", ".join(RECOVERY_COLS)} FROM '{f}' WHERE {aoi_where()}
        """).df()
        short = f.split("\\")[-1].replace(".parquet", "")
        d["source_file"] = short
        eco_frames.append(d)
        print(f"  {short}: {n:,} rows in AOI "
              f"(bioregion_id values present: {sorted(d['bioregion_id'].unique().tolist())})")

print()
print("=" * 70)
print("STEP 2: geographic de-duplication (pixel_id is NOT a reliable key --")
print("        see README for evidence; using rounded lat/lon instead)")
print("=" * 70)

def add_round(df):
    df = df.copy()
    df["rlat"] = df["latitude"].round(5)
    df["rlon"] = df["longitude"].round(5)
    return df

bio30 = add_round(bio30)
eco_frames = [add_round(d) for d in eco_frames]

# priority order: bio30 first (matches this pilot's target bioregion), then
# eco files in descending order of AOI row count (larger contribution first)
eco_frames.sort(key=len, reverse=True)

kept = bio30.copy()
kept_keys = set(zip(kept["rlat"], kept["rlon"]))
alt_score_map = {}  # (rlat,rlon) -> (other_source, other_recovery_score) for dup pixels found later

all_layers = [("recovery_scores_bio30", bio30)] + [(d["source_file"].iloc[0], d) for d in eco_frames]

# First pass: record, for every geographic key, every (source, recovery_score) pair
score_by_key = {}
for name, d in all_layers:
    for rlat, rlon, rs in zip(d["rlat"], d["rlon"], d["recovery_score"]):
        score_by_key.setdefault((rlat, rlon), []).append((name, rs))

added_frames = [bio30]
for d in eco_frames:
    new_rows = d[~d.apply(lambda r: (r["rlat"], r["rlon"]) in kept_keys, axis=1)]
    print(f"  {d['source_file'].iloc[0]}: {len(new_rows):,} new geographic pixels added "
          f"(of {len(d):,} total in AOI)")
    kept_keys.update(zip(new_rows["rlat"], new_rows["rlon"]))
    added_frames.append(new_rows)

baseline = pd.concat(added_frames, ignore_index=True)
baseline["dup_in_other_source"] = baseline.apply(
    lambda r: len(score_by_key[(r["rlat"], r["rlon"])]) > 1, axis=1)

def other_score(row):
    entries = score_by_key[(row["rlat"], row["rlon"])]
    others = [rs for name, rs in entries if name != row["source_file"]]
    return others[0] if others else np.nan

baseline["other_source_recovery_score"] = baseline.apply(other_score, axis=1)
baseline = baseline.drop(columns=["rlat", "rlon"])

print(f"\n  TOTAL unique recovering pixels in AOI (geographic dedup): {len(baseline):,}")
print(f"  Pixels scored under >1 stratification (bio vs eco reference set): "
      f"{baseline['dup_in_other_source'].sum():,}")

print()
print("=" * 70)
print("STEP 3: sample trajectory_classification_30m.tif at each pixel")
print("=" * 70)

with open(DATA_DIR + r"\trajectory_classification_30m.json") as f:
    legend = json.load(f)["class_values"]

with rasterio.open(DATA_DIR + r"\trajectory_classification_30m.tif") as src:
    coords = list(zip(baseline["longitude"].values, baseline["latitude"].values))
    vals = np.array([v[0] for v in src.sample(coords)], dtype=np.int64)

baseline["trajectory_class"] = vals
baseline["trajectory_class_label"] = baseline["trajectory_class"].map(
    {int(k): v for k, v in legend.items()})
n_nodata = (baseline["trajectory_class"] == 0).sum()
print(f"  Raster sampled for {len(baseline):,} pixels; "
      f"{len(baseline) - n_nodata:,} classified, {n_nodata:,} nodata(0)/NIAPS-excluded")

print()
print("=" * 70)
print("STEP 4: join trajectory_analysis_results.parquet (sen_slope, mk_z, ")
print("        mk_p_value, cluster) -- nearest point within 20 m")
print("=" * 70)

# widen search box slightly so edge points can still find a nearest neighbour
BUF = 0.02
traj = con.execute(f"""
    SELECT pixel_id AS traj_pixel_id, latitude AS traj_lat, longitude AS traj_lon,
           sen_slope, mk_z, mk_p_value, cluster AS trajectory_cluster
    FROM '{DATA_DIR}\\trajectory_analysis_results.parquet'
    WHERE latitude BETWEEN {LAT_MIN - BUF} AND {LAT_MAX + BUF}
      AND longitude BETWEEN {LON_MIN - BUF} AND {LON_MAX + BUF}
""").df()
print(f"  trajectory_analysis_results rows in AOI+buffer: {len(traj):,}")

for c in ["sen_slope", "mk_z", "mk_p_value", "trajectory_cluster",
          "traj_join_method", "traj_join_dist_m"]:
    baseline[c] = np.nan
baseline["traj_join_method"] = "none"

if len(traj) > 0:
    tree = BallTree(np.radians(traj[["traj_lat", "traj_lon"]].values), metric="haversine")
    q = np.radians(baseline[["latitude", "longitude"]].values.astype(np.float64))
    dist, idx = tree.query(q, k=1)
    dist_m = dist[:, 0] * EARTH_R_M
    idx = idx[:, 0]

    within = dist_m <= NEAREST_TOL_M
    print(f"  matches within {NEAREST_TOL_M:.0f} m: {within.sum():,} / {len(baseline):,} "
          f"({100*within.sum()/len(baseline):.3f}%)")

    matched = traj.iloc[idx].reset_index(drop=True)
    baseline.loc[within, "sen_slope"] = matched.loc[within, "sen_slope"].values
    baseline.loc[within, "mk_z"] = matched.loc[within, "mk_z"].values
    baseline.loc[within, "mk_p_value"] = matched.loc[within, "mk_p_value"].values
    baseline.loc[within, "trajectory_cluster"] = matched.loc[within, "trajectory_cluster"].values
    baseline.loc[within, "traj_join_dist_m"] = dist_m[within]
    baseline.loc[within, "traj_join_method"] = "nearest_point_20m"

print()
print("=" * 70)
print("STEP 5: benchmarked_condition.parquet / reference_departure_with_intervals")
print("        (checked -- 0 rows fall in this AOI; see README caveat)")
print("=" * 70)
for c in ["HCAS_score", "comp_dep", "NBR_diff", "NDMI_diff", "NDWI_diff"]:
    baseline[c] = np.nan
baseline["hcas_join_method"] = "no_data_in_aoi"

print()
print("=" * 70)
print("STEP 6: write outputs")
print("=" * 70)

# Column order
final_cols = [
    "pixel_id", "latitude", "longitude", "source_file", "bioregion_id", "eco_id",
    "sanlc_2022", "niaps",
    "gpp_slope", "svh_slope",
    "a_gpp_pctl", "a_svh_pctl",
    "b_gpp_pctl", "b_svh_pctl", "b_gpp_ratio", "b_svh_ratio",
    "c_eco_sim", "c_eco_pctl", "c_local_sim", "c_local_pctl",
    "composite_gpp", "composite_svh", "recovery_score",
    "dup_in_other_source", "other_source_recovery_score",
    "sen_slope", "mk_z", "mk_p_value", "trajectory_cluster",
    "traj_join_method", "traj_join_dist_m",
    "trajectory_class", "trajectory_class_label",
    "HCAS_score", "comp_dep", "NBR_diff", "NDMI_diff", "NDWI_diff", "hcas_join_method",
]
baseline = baseline[final_cols]

out_pq = OUT_DIR + r"\baseline_existing.parquet"
baseline.to_parquet(out_pq, compression="zstd", index=False)
print(f"  Saved {out_pq}  rows={len(baseline):,}  cols={len(baseline.columns)}")

# quick coverage summary for README
print()
print("=" * 70)
print("COVERAGE SUMMARY (% non-null)")
print("=" * 70)
for c in baseline.columns:
    non_null = baseline[c].notna().mean() * 100
    print(f"  {c:<28} {non_null:6.2f}%")

baseline.describe(include="all").T.to_csv(OUT_DIR + r"\_describe_tmp.csv")
print("\nDone.")
