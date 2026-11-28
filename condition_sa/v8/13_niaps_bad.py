"""v8 experiment 13: move natural points flagged by NIAPS (invasive alien plants) to the bad end.

NIAPS (niaps_binary_30m.tif, EPSG:4326) marks 30 m cells with invasive alien
plants. A "natural" reference point in a NIAPS cell may be invaded rather than
intact, so here such points leave the good pool and join the converted pool.

  flag     centre   the point's own cell is NIAPS
           f5       5 or more of the 3 x 3 cells are NIAPS (dense)
           any      any of the 3 x 3 cells is NIAPS
  rules    drop     flagged naturals leave the good pool only
           move     flagged naturals leave the good pool and join the bad pool
           random   as move, with the same number of random naturals (5 draws;
                    separates "which points" from "how many points")
           S+move   stable quarter of the unflagged naturals vs converted + 10%
                    most variable naturals + flagged naturals; and its two-stage

Judged as 12_other_cores.py: thicket training plots + 1,500 cropland probes, and
natural vs cropland per bioregion (out of fold, knndm, TWCV weights). Nationally
the AUC is given against all natural points and against unflagged ones only
(moving flagged points to the bad end lowers flagged naturals by construction).
No plot labels in any reference.
Output: v8/results/niaps_thicket.json, niaps_bioregions.parquet, niaps_national.json
"""
from __future__ import annotations

import importlib.util
import json
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.stats import wilcoxon

import lib
from lib import EMB, metrics

spec = importlib.util.spec_from_file_location("oc", lib.HERE / "12_other_cores.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)

OUT = lib.HERE / "results"
RASTER = lib.HERE.parents[2] / "data" / "niaps_binary_30m.tif"
NAT_CACHE = lib.HERE / "data" / "niaps_national.parquet"
FLAGS = ("centre", "f5", "any")
N_RAND = 5


def sample_niaps(df):
    """Centre cell and 3 x 3 fraction of NIAPS at each point (lon/lat)."""
    with rasterio.open(RASTER) as ds:
        inv = ~ds.transform
        c, r = inv * (df["lon"].to_numpy(), df["lat"].to_numpy())
        c, r = np.floor(c).astype(int), np.floor(r).astype(int)
        cen = np.zeros(len(df), np.int8)
        frac = np.zeros(len(df), np.float32)
        for i in range(len(df)):
            a = ds.read(1, window=Window(c[i] - 1, r[i] - 1, 3, 3), boundless=True, fill_value=0)
            cen[i], frac[i] = a[1, 1] > 0, (a > 0).mean()
    return cen, frac


def flags(cen, frac):
    return {"centre": cen.astype(bool), "f5": frac >= 5 / 9 - 1e-6, "any": frac > 0}


def score_rules(Zq, xyq, Zg, xyg, Zb, xyb, st, fl, rng):
    """DoR for every rule. `fl` = dict of boolean flags over the good pool."""
    T = {}
    tp = lambda m: oc.topk(Zq, xyq, Zg[m], xyg[m])           # noqa: E731
    allg = np.ones(len(Zg), bool)
    tB = oc.topk(Zq, xyq, Zb, xyb)
    mG = oc.mk(tp(allg))
    out = {"baseline": oc.dor(mG, oc.mk(tB))}
    lo = st <= np.nanquantile(st, 0.10)
    for name, f in fl.items():
        tGf, tF = tp(~f), tp(f)
        mGf = oc.mk(tGf)
        out[f"drop_{name}"] = oc.dor(mGf, oc.mk(tB))
        out[f"move_{name}"] = oc.dor(mGf, oc.mk(tB, tF))
        out[f"bad_only_{name}"] = oc.dor(mG, oc.mk(tB, tF))
        rr = []
        for _ in range(N_RAND):
            m = np.zeros(len(Zg), bool)
            m[rng.choice(len(Zg), int(f.sum()), replace=False)] = True
            rr.append(oc.dor(oc.mk(tp(~m)), oc.mk(tB, tp(m))))
        out[f"random_{name}"] = rr
        # stability rules on the unflagged naturals, flagged ones in the bad end
        hi = (st >= np.nanquantile(st[~f], 0.75)) & ~f
        out[f"S+move_{name}"] = oc.dor(oc.mk(tp(hi)), oc.mk(tB, tp(lo & ~f), tF))
    hi = st >= np.nanquantile(st, 0.75)
    out["S"] = oc.dor(oc.mk(tp(hi)), oc.mk(tB, tp(lo)))
    return out


def thicket(rng):
    spec8 = importlib.util.spec_from_file_location("gb", lib.HERE / "08_good_vs_bad.py")
    gb = importlib.util.module_from_spec(spec8)
    spec8.loader.exec_module(gb)
    d = lib.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    Zq, xyq = d.probes()
    fl = flags(d.good["niaps"].to_numpy(), d.good["niaps_frac3"].to_numpy())
    st = -d.good["iav"].to_numpy()
    S = score_rules(Zq, xyq, d.Zg, d.xy_g, d.Zb, d.xy_b, st, fl, rng)
    ci = np.setdiff1d(np.flatnonzero(d.bad["cultivated_test"].to_numpy().astype(bool)), d.conv_probe)
    gi = rng.choice(len(d.Zg), min(4000, len(d.Zg)), replace=False)
    Zn, xyn = np.vstack([d.Zg[gi], d.Zb[ci]]), np.vstack([d.xy_g[gi], d.xy_b[ci]])
    Tn = oc.dor(oc.mk(oc.topk(Zn, xyn, d.Zg, d.xy_g)), oc.mk(oc.topk(Zn, xyn, d.Zb, d.xy_b)))
    yn = np.r_[np.ones(len(gi), bool), np.zeros(len(ci), bool)]
    thr = gb.youden(Tn[np.isfinite(Tn)], yn[np.isfinite(Tn)])
    T = S["baseline"]
    for c in ["S"] + [f"S+move_{f}" for f in FLAGS]:
        S["2stage:" + c] = np.where(T >= thr, 10.0 + np.where(np.isfinite(S[c]), S[c], T), T)

    def ev(v):
        m = metrics(d.cls, v[:n_plot], v[n_plot:])
        m["bacc3"] = lib.ordinal_bacc(d.cls, v[:n_plot], fold, xy=d.xy_p)
        return {k: float(m[k]) for k in ("auc_is", "auc_im", "auc_ms", "rho3", "bacc3",
                                          "auc_int_vs_conv", "auc_sev_vs_conv")}
    res = {}
    for name, v in S.items():
        if isinstance(v, list):
            e = [ev(x) for x in v]
            res[name] = {k: round(float(np.mean([x[k] for x in e])), 4) for k in e[0]}
            res[name]["rho3_sd"] = round(float(np.std([x["rho3"] for x in e])), 4)
        else:
            res[name] = {k: round(x, 4) for k, x in ev(v).items()}
    pf = d.plots["niaps"].fillna(0).to_numpy().astype(bool)
    diag = {"n_good": int(len(d.Zg)), **{f"n_flag_{k}": int(v.sum()) for k, v in fl.items()},
            "plots_flagged_share": {c: round(float(pf[d.cls == c].mean()), 4) for c in ("intact", "moderate", "severe")},
            "plots_frac3_mean": {c: round(float(np.nanmean(d.plots["niaps_frac3"].to_numpy()[d.cls == c])), 4)
                                 for c in ("intact", "moderate", "severe")},
            "converted_flagged_share": round(float(d.bad["niaps"].fillna(0).mean()), 4),
            # where flagged naturals sit on the current score: percentile among all naturals
            "flagged_naturals_iav_vs_rest": [round(float(np.median(d.good["iav"][fl["centre"]])), 4),
                                             round(float(np.median(d.good["iav"][~fl["centre"]])), 4)]}
    return res, diag


def region(name, df, rng):
    t0 = time.time()
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < oc.MIN_LAB or crop.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND:
        return None
    W = oc.fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), seed=lib.SEED)
    Z, xy = W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy()
    fl_all = flags(df["niaps"].to_numpy(), df["niaps_frac3"].to_numpy())
    use = [k for k in FLAGS if (fl_all[k] & good).sum() >= 3 * lib.K]     # enough flagged naturals for a pool
    lab = np.flatnonzero(good | crop)
    fr = oc.knndm_folds(xy[lab], xy[aband], seed=lib.SEED)
    tw = oc.knndm.twcv_weights(xy[lab], xy[aband], fr.fold)
    fold = np.full(len(df), -1)
    fold[lab] = fr.fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw.weights
    probe = crop.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= oc.PROBE_CAP else rng.choice(gi, oc.PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    st_all = -df["iav"].to_numpy()
    scores = {}
    for f in range(fr.k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        G = np.flatnonzero(good & (fold != f))
        B = np.flatnonzero((crop & (fold != f)) | built)
        fl = {k: fl_all[k][G] for k in use}
        out = score_rules(Z[q], xy[q], Z[G], xy[G], Z[B], xy[B], st_all[G], fl, rng)
        for r, v in out.items():
            if isinstance(v, list):
                for j, x in enumerate(v):
                    scores.setdefault(f"{r}#{j}", np.full(len(df), np.nan))[q] = x
            else:
                scores.setdefault(r, np.full(len(df), np.nan))[q] = v
    T = scores["baseline"]
    for c in ["S"] + [f"S+move_{f}" for f in FLAGS]:
        if c not in scores:
            continue
        O = np.full(len(df), np.nan)
        for f in range(fr.k):
            te = probe & (fold == f)
            tr = probe & (fold >= 0) & (fold != f) & np.isfinite(T)
            if te.any():
                thr = oc.lib_youden(T[tr], good[tr])
                Cf = np.where(np.isfinite(scores[c][te]), scores[c][te], T[te])
                O[te] = np.where(T[te] >= thr, 10.0 + Cf, T[te])
        scores["2stage:" + c] = O
    m = probe & (fold >= 0)
    clean = m & ~(good & fl_all["any"])             # cropland + naturals with no NIAPS in 3 x 3
    rows = []
    b_all, b_cl = oc.wauc(good[m], T[m], wt[m]), oc.wauc(good[clean], T[clean], wt[clean])
    for r, v in scores.items():
        a, c = oc.wauc(good[m], v[m], wt[m]), oc.wauc(good[clean], v[clean], wt[clean])
        rows.append({"region": name, "rule": r, "auc_twcv": a, "d_auc": a - b_all,
                     "auc_clean": c, "d_auc_clean": c - b_cl,
                     "n_natural": int(good[m].sum()), "n_crop": int(crop[m].sum()),
                     "flag_share_nat": float(fl_all["centre"][good].mean()),
                     "flag_share_crop": float(fl_all["centre"][crop].mean())})
    print(f"{name:>18}: nat {int(good[m].sum()):5d} (NIAPS {fl_all['centre'][good].mean():.1%})  base {b_all:.3f}  "
          f"move_centre {next((x['auc_twcv'] for x in rows if x['rule'] == 'move_centre'), np.nan):.3f}  "
          f"({time.time() - t0:.0f}s)", flush=True)
    return rows


def main():
    t0 = time.time()
    rng = np.random.default_rng(lib.SEED)
    res_t, diag = thicket(rng)
    (OUT / "niaps_thicket.json").write_text(json.dumps({"scores": res_t, "diag": diag}, indent=1))
    print(json.dumps(diag, indent=1))
    with pd.option_context("display.width", 250):
        print(pd.DataFrame(res_t).T.to_string(), flush=True)

    N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    if NAT_CACHE.exists():
        nc = pd.read_parquet(NAT_CACHE)
    else:
        cen, frac = sample_niaps(N)
        nc = pd.DataFrame({"pid": N["pid"], "niaps": cen, "niaps_frac3": frac})
        nc.to_parquet(NAT_CACHE, index=False)
    N = N.merge(nc, on="pid", how="left")
    print(f"national NIAPS centre share: natural {N.loc[N.role == 'good', 'niaps'].mean():.3f}, "
          f"cropland {N.loc[N.cultivated_test.astype(bool) & (N.role == 'bad'), 'niaps'].mean():.3f}", flush=True)
    rows = []
    for b, df in N.groupby("bioregion_id"):
        r = region(str(int(b)), df.reset_index(drop=True), rng)
        if r:
            rows += r
    Tb = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    Tb = Tb[(Tb["set"] == "national") & (Tb["bioregion_id"] == 20)].reset_index(drop=True)
    Tb = Tb.merge(pd.read_parquet(lib.HERE / "data" / "niaps.parquet")[["pid", "niaps", "niaps_frac3"]], on="pid", how="left")
    Tb[["niaps", "niaps_frac3"]] = Tb[["niaps", "niaps_frac3"]].fillna(0)
    r = region("20-thicket-blocks", Tb, rng)
    if r:
        rows += r
    res = pd.DataFrame(rows)
    res["rule_base"] = res["rule"].str.split("#").str[0]
    # random draws: average per region first
    res = res.groupby(["region", "rule_base"], as_index=False).mean(numeric_only=True).rename(columns={"rule_base": "rule"})
    res.to_parquet(OUT / "niaps_bioregions.parquet", index=False)
    summ = []
    for ru, g in res[res["rule"] != "baseline"].groupby("rule"):
        rec = {"rule": ru, "n": int(g["d_auc"].notna().sum())}
        for col in ("d_auc", "d_auc_clean"):
            x = g[col].dropna()
            rec |= {f"{col}_median": round(float(x.median()), 4), f"{col}_better": int((x > 0.0005).sum()),
                    f"{col}_worse": int((x < -0.0005).sum()),
                    f"{col}_p": float(wilcoxon(x).pvalue) if (x != 0).any() else 1.0}
        summ.append(rec)
    summ = pd.DataFrame(summ).sort_values("d_auc_clean_median", ascending=False)
    (OUT / "niaps_national.json").write_text(json.dumps({"summary": summ.to_dict("records")}, indent=1))
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(summ.to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
