"""Inter-annual variability (IAV, the stability measure of the reference criterion 4) by expert condition class
(user comment 15 Nov: "the expert labels also show variability is lower for intact areas").
IAV = mean over 2017-2025 of the cosine distance between a point's unit embedding and its multi-year mean unit
embedding (as 00c_prep_national.py). Expert test points (Van der Merwe et al. in prep.; consensus labels) and the
2,353 training plots of the thicket condition map; cropland of the Albany Thicket sample as yardstick
(share below the 5th percentile of cropland IAV = the stability criterion).
Output: v8/bo/runs/methods_checks/iav_by_condition.json. Run: pixi run python v8/iav_by_condition.py"""
import glob, json
import numpy as np, pandas as pd
from scipy import stats

def iav_from_shards(pids):
    fs = glob.glob("national/data/aef/thicket/20*.parquet")
    A = [f"A{i:02d}" for i in range(64)]
    parts = []
    for f in fs:
        d = pd.read_parquet(f)
        d = d.rename(columns={"point_id": "pid"}); d = d[d.pid.isin(pids)]
        if len(d):
            d = d.dropna(subset=A); parts.append(d)
    e = pd.concat(parts)
    U = e[A].to_numpy(np.float64).copy(); U /= np.linalg.norm(U, axis=1, keepdims=True)
    e[A] = U
    M = e.groupby("pid")[A].mean()
    M = M.div(np.linalg.norm(M.to_numpy(), axis=1), axis=0)
    cs = (e[A].to_numpy() * M.loc[e.pid, A].to_numpy()).sum(1)
    e["d"] = 1 - cs
    g = e.groupby("pid").agg(iav=("d", "mean"), n=("d", "size"))
    return g[g.n >= 3].iav

out = {}
t = pd.read_parquet("v8/data/test_points.parquet", columns=["pid", "consensus", "efg", "bioregion_id"])
t["iav"] = t.pid.map(iav_from_shards(set(t.pid)))
P = pd.read_parquet("v8/data/points.parquet", columns=["pid", "set", "role", "cls", "efg", "bioregion_id", "iav", "cultivated_test"])
crop = P[(P.role == "bad") & P.cultivated_test.astype(bool)]
thicket_bios = set(t.bioregion_id.dropna().unique())
c5 = {b: float(np.nanquantile(crop[crop.bioregion_id == b].iav, .05)) for b in thicket_bios if (crop.bioregion_id == b).sum() >= 40}
for name, d, lab in (("expert_test_points", t, "consensus"), ("training_plots", P[P.set == "plot"], "cls")):
    d = d.dropna(subset=["iav"])
    rows = {}
    for c in ("intact", "moderate", "severe", "transformed"):
        x = d[d[lab] == c]
        if not len(x):
            continue
        thr = x.bioregion_id.map(c5)
        rows[c] = {"n": int(len(x)), "median_iav": float(x.iav.median()), "q25": float(x.iav.quantile(.25)),
                   "q75": float(x.iav.quantile(.75)), "share_stable_5pct_crop": float((x.iav <= thr).mean())}
    a = d[d[lab].isin(["intact", "moderate", "severe"])]
    rho = stats.spearmanr(a[lab].map({"intact": 0, "moderate": 1, "severe": 2}), a.iav)
    auc = stats.mannwhitneyu(a[a[lab] == "severe"].iav, a[a[lab] == "intact"].iav).statistic / ((a[lab] == "severe").sum() * (a[lab] == "intact").sum())
    rows["spearman_class_vs_iav"] = [float(rho.statistic), float(rho.pvalue)]
    rows["auc_severe_gt_intact"] = float(auc)
    out[name] = rows
out["crop_iav_median_thicket_bios"] = float(crop[crop.bioregion_id.isin(thicket_bios)].iav.median())
json.dump(out, open("v8/bo/runs/methods_checks/iav_by_condition.json", "w"), indent=1)
print(json.dumps(out, indent=1))
