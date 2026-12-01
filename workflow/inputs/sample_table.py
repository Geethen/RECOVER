# National sample prep (meta.parquet in aef/sample). Same embedding/iav logic as inputs/thicket_plot_points.py
# (inputs/thicket_plot_points.py is a top-level script and not importable, so the logic is replicated verbatim).
import paths
import glob, time, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
t0 = time.time()
D = str(paths.EXTRACTED / 'aef' / 'sample') + '/'
OUT = str(paths.POINTS) + '/'
os.makedirs(OUT, exist_ok=True)
meta = pd.read_parquet(D + 'meta.parquet')
if 'kind' in meta: meta = meta[meta.kind != 'expert']
meta = meta.drop_duplicates('pid')
base = meta[['pid', 'role', 'bioregion_id', 'x', 'y', 'lon', 'lat', 'cultivated_test', 'block']].copy()
base['cultivated_test'] = base.cultivated_test.fillna(False).astype(bool)
want = list(set(base.pid))
A = [f'A{i:02d}' for i in range(64)]
frames = []
for f in sorted(glob.glob(D + '[0-9][0-9][0-9][0-9]_*.parquet')):
    yr = int(os.path.basename(f)[:4])
    if not 2017 <= yr <= 2025: continue
    t = pq.read_table(f, columns=['point_id', 'year'] + A, filters=[('point_id', 'in', want)])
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
iav_1721 = iav_sub(2017, 2021)
y22 = emb.year.to_numpy() == 2022
e22 = pd.DataFrame(V[y22], columns=A); e22['pid'] = pids[y22]
Mc = [f'M{i:02d}' for i in range(64)]
res = pd.DataFrame(M, columns=Mc)
res['pid'] = uniq; res['n_years'] = cnt.astype(int); res['iav'] = iav; res['iav_1721'] = iav_1721
df = base.merge(e22, on='pid', how='inner').merge(res, on='pid', how='left')
print('points without 2022:', len(base) - len(df), 'of', len(base))
for c in A + Mc: df[c] = df[c].astype(np.float32)
df = df[['pid', 'role', 'bioregion_id', 'x', 'y', 'lon', 'lat', 'cultivated_test', 'block'] + A + Mc + ['n_years', 'iav', 'iav_1721']]
df.to_parquet(OUT + 'national_points.parquet', index=False)
print(df.role.value_counts())
print(df.assign(good=df.role == 'good', bad=df.role == 'bad', unl=df.role == 'unlabelled')
        .groupby('bioregion_id')[['good', 'bad', 'cultivated_test', 'unl']].sum().astype(int))
print(df.n_years.value_counts().sort_index())
print('NaN in A/M', df[A].isna().any().any(), df[Mc].isna().any().any())
rt = round(time.time() - t0)
with open(OUT + 'README_prep.md', 'a') as f:
    f.write(f"""
# national_points.parquet
Produced by workflow/inputs/sample_table.py from national/data/aef/sample (meta.parquet + yearly shards 2017-2025). Rows: {len(df)} (one per meta point with a 2022 embedding; expert rows excluded). Roles: {df.role.value_counts().to_dict()}.
Columns: pid, role (good/bad/unlabelled), bioregion_id, x, y (Albers m), lon, lat, cultivated_test (bool), block,
A00..A63 (2022 embedding, float32), M00..M63 (mean of L2-unit yearly embeddings 2017-2025, float32),
n_years, iav, iav_1721 (identical definitions to points.parquet: iav over all available years, iav_1721 over 2017-2021 only; NaN if fewer than 3 years).
Duplicate (point_id, year) dropped; point-years with any non-finite A dropped before aggregation.
""")
print('runtime', rt, 's')
