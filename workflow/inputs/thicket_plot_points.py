"""Builds the analysis table of the thicket plots and the national points that share their AEF blocks.

Plots are the expert-labelled training plots (train_class intact, moderate or severe) with their ecological functional
group (EFG); no consensus or DoR columns are used. National points are the reference and converted points of the same
blocks (these supply the contrast pools). For every point the table holds the 2022 embedding (A00..A63), the mean of the
unit-length yearly embeddings 2017-2025 (M00..M63), the number of years, and temporal summaries of the unit yearly
embeddings:
  iav        mean(1 - cosine(yearly embedding, M)); NaN if fewer than 3 years
  iav_1721, iav_1722   the same over 2017-2021 and 2017-2022
  iav_detr   as iav after removing each band's linear trend over years (OLS on year per band, subtract the fit, add
             back the band mean, re-normalise), cosine against M
  d1922      1 - cosine(2019, 2022) (2019 is a drought trough, 2022 a wet peak); NaN if either year is missing
  maxjump    largest 1 - cosine between consecutive available years
  d_conv_m   Euclidean (x, y) distance to the nearest national 'bad' (converted) point, excluding the point itself
  Y19_00..Y19_63   unit-length 2019 embedding
Years with any non-finite embedding value are dropped before aggregation, and only points with a 2022 embedding
are kept.

Inputs:  data/extracted/aef/thicket/meta.parquet, expert_points_scored.csv and the yearly shards <year>_*.parquet
Outputs: data/points/points.parquet; a description of the columns in data/points/README_prep.md
Run:     pixi run python workflow/inputs/thicket_plot_points.py
"""
import paths
import glob, time, os
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa
from scipy.spatial import cKDTree
t0 = time.time()
D = str(paths.EXTRACTED / 'aef' / 'thicket') + '/'
OUT = str(paths.POINTS) + '/'
os.makedirs(OUT, exist_ok=True)
meta = pd.read_parquet(D + 'meta.parquet')
ex = pd.read_csv(D + 'expert_points_scored.csv')
ex = ex[ex.train_class.isin(['intact', 'moderate', 'severe'])].copy()
ex['efg'] = ex['EFG'].fillna(ex['efg']) if 'EFG' in ex else ex['efg']
ex = ex[['pid', 'train_class', 'efg']]
print('plots', len(ex), 'efg NaN', ex.efg.isna().sum())

m = meta.set_index('pid')
pl = ex.merge(meta[['pid', 'bioregion_id', 'x', 'y', 'lon', 'lat']], on='pid', how='left')
print('plots missing in meta:', pl.x.isna().sum())
pl = pl.dropna(subset=['x']).rename(columns={'train_class': 'cls'})
pl['set'] = 'plot'; pl['role'] = 'plot'; pl['cultivated_test'] = False
nat = meta[meta.kind == 'national'].copy()
nat['set'] = 'national'; nat['cls'] = None; nat['efg'] = None
cols = ['pid', 'set', 'role', 'cls', 'efg', 'bioregion_id', 'x', 'y', 'lon', 'lat', 'cultivated_test']
base = pd.concat([pl[cols], nat[cols]], ignore_index=True)
base['cultivated_test'] = base.cultivated_test.fillna(False).astype(bool)
assert base.pid.is_unique, 'dup pids between plots and national'
want = set(base.pid)
A = [f'A{i:02d}' for i in range(64)]
frames = []
for f in sorted(glob.glob(D + '[0-9][0-9][0-9][0-9]_*.parquet')):
    t = pq.read_table(f, columns=['point_id', 'year'] + A,
                      filters=[('point_id', 'in', list(want))])
    if t.num_rows: frames.append(t.to_pandas())
emb = pd.concat(frames, ignore_index=True)
emb = emb.drop_duplicates(['point_id', 'year'])
fin = np.isfinite(emb[A].to_numpy(np.float64)).all(1)
print('non-finite point-years dropped:', (~fin).sum())
emb = emb[fin].reset_index(drop=True)
print('embedding rows', len(emb), 'elapsed', round(time.time() - t0))
V = emb[A].to_numpy(np.float32)
nrm = np.linalg.norm(V, axis=1, keepdims=True)
U = V / np.where(nrm == 0, 1, nrm)
emb['_i'] = np.arange(len(emb))
pids = emb.point_id.to_numpy()
codes, uniq = pd.factorize(pids)
n = len(uniq)
S = np.zeros((n, 64)); np.add.at(S, codes, U)
cnt = np.bincount(codes, minlength=n)
M = (S / cnt[:, None]).astype(np.float32)
Mu = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
cs = (U * Mu[codes]).sum(1)
iav = np.bincount(codes, weights=1 - cs, minlength=n) / cnt
iav[cnt < 3] = np.nan
def iav_sub(y0, y1):
    m = (emb.year.to_numpy() >= y0) & (emb.year.to_numpy() <= y1)
    c = codes[m]; Um = U[m]
    k = np.bincount(c, minlength=n)
    Ss = np.zeros((n, 64)); np.add.at(Ss, c, Um)
    Ms = (Ss / np.maximum(k, 1)[:, None]).astype(np.float32)
    Ms = Ms / np.maximum(np.linalg.norm(Ms, axis=1, keepdims=True), 1e-12)
    cs_ = (Um * Ms[c]).sum(1)
    out = np.bincount(c, weights=1 - cs_, minlength=n) / np.maximum(k, 1)
    out[k < 3] = np.nan
    return out
iav_1721 = iav_sub(2017, 2021); iav_1722 = iav_sub(2017, 2022)
# temporal metrics (per point, on unit-normalised yearly embeddings)
yrs = emb.year.to_numpy()
order = np.lexsort((yrs, codes))
starts = np.concatenate([[0], np.cumsum(cnt)])
d1922 = np.full(n, np.nan); maxjump = np.full(n, np.nan); iav_detr = np.full(n, np.nan)
for k in range(n):
    idx = order[starts[k]:starts[k + 1]]
    u = U[idx].astype(np.float64); yy = yrs[idx].astype(np.float64)
    ys = list(yy)
    if 2019 in ys and 2022 in ys:
        d1922[k] = 1 - u[ys.index(2019)] @ u[ys.index(2022)]
    if len(idx) >= 2:
        maxjump[k] = (1 - (u[:-1] * u[1:]).sum(1)).max()
    if len(idx) >= 3:
        yc = yy - yy.mean()
        beta = (yc[:, None] * (u - u.mean(0))).sum(0) / (yc ** 2).sum()
        r = u - (u.mean(0) + yc[:, None] * beta) + u.mean(0)
        r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        iav_detr[k] = (1 - r @ Mu[k]).mean()
y22 = emb.year.to_numpy() == 2022
e22 = pd.DataFrame(V[y22], columns=A); e22['pid'] = pids[y22]
Y19 = [f'Y19_{i:02d}' for i in range(64)]
y19 = emb.year.to_numpy() == 2019
e19 = pd.DataFrame(U[y19], columns=Y19); e19['pid'] = pids[y19]
res = pd.DataFrame(M, columns=[f'M{i:02d}' for i in range(64)])
res['pid'] = uniq; res['n_years'] = cnt.astype(int); res['iav'] = iav
res['iav_detr'] = iav_detr; res['d1922'] = d1922; res['maxjump'] = maxjump
res['iav_1721'] = iav_1721; res['iav_1722'] = iav_1722
df = base.merge(e22, on='pid', how='inner').merge(res, on='pid', how='left').merge(e19, on='pid', how='left')
print('dropped without 2022:', len(base) - len(df))
bad = nat[nat.role == 'bad']
tree = cKDTree(bad[['x', 'y']].to_numpy())
xy = df[['x', 'y']].to_numpy()
d, i = tree.query(xy, k=2)
isbad = (df.set == 'national') & (df.role == 'bad')
df['d_conv_m'] = np.where(isbad, d[:, 1], d[:, 0])
for c in A + Y19 + [f'M{i:02d}' for i in range(64)]: df[c] = df[c].astype(np.float32)
df = df[cols + A + [f'M{i:02d}' for i in range(64)] + ['n_years', 'iav', 'd_conv_m', 'iav_detr', 'd1922', 'maxjump', 'iav_1721', 'iav_1722'] + Y19]
df.to_parquet(OUT + 'points.parquet', index=False)
print(df.groupby(['set', 'role', 'cls'], dropna=False).size())
print(df.groupby(['set', 'bioregion_id']).size().unstack(0).fillna(0).astype(int))
print(df.n_years.value_counts().sort_index())
nn = np.linalg.norm(df[A].to_numpy(), axis=1)
print('A norm min/mean/max', nn.min(), nn.mean(), nn.max())
print(df[['iav', 'd_conv_m']].describe())
print('NaN in A/M', df[A].isna().any().any(), df[[c for c in df if c.startswith('M')]].isna().any().any())
n_pl = (df.set == 'plot').sum(); n_na = (df.set == 'national').sum()
cnts = df.groupby(['set', 'role', 'cls'], dropna=False).size().to_string()
open(OUT + 'README_prep.md', 'w').write(f"""# Thicket plot points: points.parquet
Produced by workflow/inputs/thicket_plot_points.py. Rows: {len(df)} ({n_pl} plots, {n_na} national). Only RF training plots (train_class in intact/moderate/severe) are used; no consensus/dor_* data.

Counts by set/role/cls:
```
{cnts}
```
Columns:
- pid, set (plot|national), role (plot or meta role: probe/good/bad/unlabelled), cls (intact/moderate/severe for plots, else None), efg (EFG for plots)
- bioregion_id, x, y (Albers m), lon, lat, cultivated_test (bool; False for plots)
- A00..A63: 2022 AlphaEarth embedding (float32)
- M00..M63: mean over available years 2017-2025 of L2-normalised yearly embedding
- n_years: number of years available
- iav: mean(1 - cos(unit yearly emb, unit M)); NaN if n_years < 3
- d_conv_m: Euclidean (x,y) distance to nearest national 'bad' point (self excluded)
- iav_detr: like iav but after removing the point's per-band linear trend over years (OLS on year per band of unit yearly embeddings, subtract fit, add back band mean, re-normalise), cosine vs unit M; NaN if n_years < 3
- d1922: 1 - cos(unit 2019, unit 2022) (2019 drought trough, 2022 wet peak); NaN if either year missing
- maxjump: max over consecutive available years of 1 - cos(unit year t, unit year t+1); NaN if n_years < 2
- iav_1721 / iav_1722: same definition as iav (unit-normalised mean of unit yearly embeddings; float32 mean) restricted to years 2017-2021 / 2017-2022; NaN if fewer than 3 of those years available
- Y19_00..Y19_63: L2-unit-normalised 2019 embedding (float32); NaN if 2019 missing
Plot efg is taken from the training CSV's EFG column, falling back to the metadata efg only if EFG is missing.
Yearly embeddings with any non-finite A00..A63 are dropped before aggregation.
Only points with a 2022 embedding are kept.
""")
print('runtime', round(time.time() - t0), 's')
