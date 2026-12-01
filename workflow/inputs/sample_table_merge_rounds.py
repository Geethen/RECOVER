"""Appends one extracted sample round (sample2, round R) to the national point table.

The embedding and iav summaries are calculated as in workflow/inputs/sample_table.py, for the new points only, and
the new rows are appended to the existing table. The existing files are left untouched; new files are written. The
NIAPS flags of the new points are sampled as in workflow/inputs/niaps_thicket_points.py (nearest cell and share of
NIAPS cells in the 3 x 3 window; cells outside the raster get niaps = -1) and appended to the NIAPS table in the same
way. Round 1 appends to national_points.parquet and niaps_national.parquet and writes the *_v2 files; round R > 1
appends to *_v<R> and writes *_v<R+1>. Round-2 points carry their own x and y (raster candidates); round-1 points
take x, y and cultivated_test from the national point table.

Inputs:  data/extracted/aef/sample2/r<R>/points.parquet and the yearly shards in the same folder,
         data/extracted/points.parquet (round 1), data/points/national_points[_v<R>].parquet,
         data/points/niaps_national[_v<R>].parquet, data/external/niaps_binary_30m.tif
Outputs: data/points/national_points_v<R+1>.parquet, data/points/niaps_national_v<R+1>.parquet
Run:     pixi run python workflow/inputs/sample_table_merge_rounds.py [R]    (R defaults to 1)
"""
import paths
import glob, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, rasterio
from rasterio.windows import Window
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1
t0 = time.time()
D = str(paths.EXTRACTED / 'aef' / 'sample2' / f'r{R}') + '/'
OUT = str(paths.POINTS) + '/'
A = [f'A{i:02d}' for i in range(64)]
Mc = [f'M{i:02d}' for i in range(64)]
pl = pd.read_parquet(D + 'points.parquet')                      # pid, lon, lat, block, role, bioregion_id
if 'x' in pl.columns:                                           # round 2: raster candidates carry their own x, y
    base = pl.rename(columns={'block': 'block_key'}).copy()
else:
    src = pd.read_parquet(paths.EXTRACTED / 'points.parquet', columns=['point_id', 'x', 'y', 'cultivated_test'])
    src['pid'] = 'nat_' + src.point_id.astype(str)
    base = pl.rename(columns={'block': 'block_key'}).merge(src.drop(columns='point_id'), on='pid', how='left')
if 'source' not in base: base['source'] = 'candidate'
SFX_IN, SFX_OUT = ('', '_v2') if R == 1 else (f'_v{R}', f'_v{R + 1}')
assert base.x.notna().all()
base['cultivated_test'] = base.cultivated_test.fillna(False).astype(bool)
base['bioregion_id'] = base.bioregion_id.astype(float)
want = list(set(base.pid))
frames = []
for f in sorted(glob.glob(D + '[0-9][0-9][0-9][0-9]_*.parquet')):
    yr = int(os.path.basename(f)[:4])
    t = pq.read_table(f, columns=['point_id', 'year'] + A, filters=[('point_id', 'in', want)])
    if t.num_rows: frames.append(t.to_pandas())
emb = pd.concat(frames, ignore_index=True).drop_duplicates(['point_id', 'year'])
fin = np.isfinite(emb[A].to_numpy(np.float64)).all(1)
print('non-finite point-years dropped:', (~fin).sum(), 'rows', len(emb), 'elapsed', round(time.time() - t0), flush=True)
emb = emb[fin].reset_index(drop=True)
V = emb[A].to_numpy(np.float32)
U = V / np.where((n_ := np.linalg.norm(V, axis=1, keepdims=True)) == 0, 1, n_)
pids = emb.point_id.to_numpy()
codes, uniq = pd.factorize(pids)
n = len(uniq)
S = np.zeros((n, 64)); np.add.at(S, codes, U)
cnt = np.bincount(codes, minlength=n)
M = (S / cnt[:, None]).astype(np.float32)
Mu = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
iav = np.bincount(codes, weights=1 - (U * Mu[codes]).sum(1), minlength=n) / cnt
iav[cnt < 3] = np.nan
def iav_sub(y0, y1):
    m = (emb.year.to_numpy() >= y0) & (emb.year.to_numpy() <= y1)
    c = codes[m]; Um = U[m]
    k = np.bincount(c, minlength=n)
    Ss = np.zeros((n, 64)); np.add.at(Ss, c, Um)
    Ms = (Ss / np.maximum(k, 1)[:, None]).astype(np.float32)
    Ms = Ms / np.maximum(np.linalg.norm(Ms, axis=1, keepdims=True), 1e-12)
    out = np.bincount(c, weights=1 - (Um * Ms[c]).sum(1), minlength=n) / np.maximum(k, 1)
    out[k < 3] = np.nan
    return out
iav_1721 = iav_sub(2017, 2021)
y22 = emb.year.to_numpy() == 2022
e22 = pd.DataFrame(V[y22], columns=A); e22['pid'] = pids[y22]
res = pd.DataFrame(M, columns=Mc)
res['pid'] = uniq; res['n_years'] = cnt.astype(int); res['iav'] = iav; res['iav_1721'] = iav_1721
new = base.merge(e22, on='pid', how='inner').merge(res, on='pid', how='left')
print('new points without 2022:', len(base) - len(new), 'of', len(base), flush=True)
for c in A + Mc: new[c] = new[c].astype(np.float32)
new = new.rename(columns={'block_key': 'block'})
old = pd.read_parquet(OUT + f'national_points{SFX_IN}.parquet')
if 'source' not in old: old['source'] = 'candidate'
cols = list(old.columns)
assert not set(new.pid) & set(old.pid)
df = pd.concat([old, new[cols]], ignore_index=True)
df.to_parquet(OUT + f'national_points{SFX_OUT}.parquet', index=False)
print('merged rows', len(old), '+', len(new), '=', len(df), df.role.value_counts().to_dict(), flush=True)

# NIAPS for the new points (same sampling as workflow/inputs/niaps_thicket_points.py)
ds = rasterio.open(paths.EXTERNAL / "niaps_binary_30m.tif")   # same raster as workflow/inputs/niaps_national_points.py
a, c0, e, f0 = ds.transform.a, ds.transform.c, ds.transform.e, ds.transform.f
cols_ = np.floor((new.lon.to_numpy() - c0) / a).astype(np.int64)
rows_ = np.floor((new.lat.to_numpy() - f0) / e).astype(np.int64)
ni = np.full(len(new), -1, np.int32); nf = np.full(len(new), np.nan)
ok = (cols_ >= 0) & (cols_ < ds.width) & (rows_ >= 0) & (rows_ < ds.height)
for i in np.flatnonzero(ok):
    arr = ds.read(1, window=Window(cols_[i] - 1, rows_[i] - 1, 3, 3), boundless=True, fill_value=0)
    ni[i] = int(arr[1, 1]); nf[i] = np.count_nonzero(arr > 0) / arr.size
nn = pd.concat([pd.read_parquet(OUT + f'niaps_national{SFX_IN}.parquet'),
                pd.DataFrame({'pid': new.pid.to_numpy(), 'niaps': ni, 'niaps_frac3': nf})], ignore_index=True)
nn.to_parquet(OUT + f'niaps_national{SFX_OUT}.parquet', index=False)
print('niaps rows', len(nn), 'outside raster', int((~ok).sum()), 'runtime', round(time.time() - t0), 's')
