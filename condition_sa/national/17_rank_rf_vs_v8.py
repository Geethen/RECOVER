"""Ranking (cut-free) companion to 16_olofsson_v8.py: SBAPP RF vs deployed v8 on the same expert reference sample.

16_ compares 3-class maps (RF arg-max vs v8 with per-EFG cuts fitted on the SBAPP training plots), so its OA
mixes the score's ranking with where the cuts sit. Here each score is judged by its ranking alone, per EFG, on
the natural (non-transformed) reference points of SBAPP's sample, labels remapped as the publication scenario B:
  RF  p_intact - p_severe from SBAPP's probability rasters (and p_intact, SBAPP's deployed score)
  v8  deployed raw v8 (deploy.score; the national spline is monotone, so the same ranking as the 0..1 score)
Metrics per EFG: AUC intact/severe, intact/moderate, moderate/severe, Spearman with intact > moderate > severe,
and J = mean of the three AUCs; also v8 with the per-EFG cuts vs RF arg-max as balanced accuracy (unweighted).
Points are the reference sample as drawn (stratified), unweighted -- a ranking check, not an area estimate.
Paired 5 km-cell bootstrap (1,000) of RF - v8.
Output: national/data/aef/thicket/rank_rf_vs_v8.json
Run: pixi run python national/17_rank_rf_vs_v8.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("o10", HERE / "10_olofsson_rf_vs_dor.py")
o10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o10)
sys.path.insert(0, str(HERE.parent / "v8"))
import deploy                                    # noqa: E402

SDIR, CLS, EMB = o10.SDIR, o10.CLS, o10.EMB
ORD = {"severe": 0, "moderate": 1, "intact": 2}
PAIRS = [("intact", "severe"), ("intact", "moderate"), ("moderate", "severe")]
N_BOOT, CELL = 1000, 5000.0


def rf_probs(year, lon, lat):
    """The three RF probability bands at each point; NaN where none / transformed (band 1 <= -0.5)."""
    pat = "RF_probability_surfaces_solid_thicket_2022-*.tif" if year == 2022 else \
        "RF_prob_surfaces_solid_thicket_2025-*.tif"
    out = np.full((len(lon), 3), np.nan, np.float32)
    done = np.zeros(len(lon), bool)
    xy = np.c_[lon, lat]
    for f in sorted(o10.SBAPP.glob(pat)):
        with rasterio.open(f) as s:
            b = s.bounds
            sel = np.where((lon >= b.left) & (lon <= b.right) & (lat >= b.bottom) & (lat <= b.top) & ~done)[0]
            if not len(sel):
                continue
            v = np.array(list(s.sample(xy[sel], indexes=[1, 2, 3])), dtype=np.float32)
            ok = np.all(np.isfinite(v), axis=1) & (v[:, 0] != -9999) & (v[:, 0] > -0.5)
            out[sel[ok]] = v[ok]
            done[sel[ok]] = True
    return out


def metrics(y, s, efg):
    r = {}
    for g in sorted(set(efg)):
        m = (efg == g) & np.isfinite(s)
        d = {}
        for a, b in PAIRS:
            k = m & np.isin(y, [a, b])
            d[f"auc_{a[:3]}_{b[:3]}"] = float(roc_auc_score(y[k] == a, s[k])) if len(set(y[k])) == 2 else np.nan
        d["J"] = float(np.nanmean([d[f"auc_{a[:3]}_{b[:3]}"] for a, b in PAIRS]))
        d["rho3"] = float(spearmanr(s[m], [ORD[c] for c in y[m]]).statistic)
        r[g] = d
    r["mean"] = {k: float(np.nanmean([r[g][k] for g in sorted(set(efg))])) for k in r[sorted(set(efg))[0]]}
    return r


def bacc(y, pred, efg):
    out = {}
    for g in sorted(set(efg)) + ["all"]:
        m = (efg == g) if g != "all" else np.ones(len(y), bool)
        out[g] = float(np.mean([(pred[m & (y == c)] == c).mean() for c in CLS]))
    return out


def main():
    m = o10._load(o10.SBAPP / "analysis" / "30_area_estimation_round2.py", "sbapp_area_round2")
    r1, _, _ = m.load_round1_base()
    r2, _ = m.load_round2_rows()
    merged, *_ = m.merge_reference_set(r1, r2)
    sp = pd.read_csv(m.POINTS_CSV, encoding="utf-8-sig")
    sp = sp[sp["id"].isin(merged.keys())].reset_index(drop=True)
    meta = pd.read_parquet(SDIR / "meta.parquet")
    ex = meta[meta["kind"] == "expert"]
    pid_of = dict(zip(o10.key(ex["lon"].to_numpy(), ex["lat"].to_numpy()), ex["pid"]))
    sp["pid"] = [pid_of.get(k) for k in o10.key(sp["lon"].to_numpy(), sp["lat"].to_numpy())]
    xy_of = meta.drop_duplicates("pid").set_index("pid")[["x", "y"]]
    sp["ref"] = [m.remap_label(merged[int(i)]["label"], o10.MODE) for i in sp["id"]]
    trn = pd.read_csv(SDIR / "expert_points_scored.csv")
    trn = trn[trn["train_class"].isin(CLS)].merge(meta[["pid", "x", "y"]], on="pid")
    trn["efg"] = trn["efg"].fillna(trn["EFG"])

    res = {"n_sample": len(sp), "years": {}}
    for year in (2025, 2022):
        P = rf_probs(year, sp["lon"].to_numpy(), sp["lat"].to_numpy())
        N = deploy.national(year)
        model = deploy.build(N, 20, year)
        E = o10.load_emb(year, set(trn["pid"]) | set(sp["pid"].dropna()))
        ok = sp["pid"].notna().to_numpy()
        X = E.reindex(sp.loc[ok, "pid"])[EMB].to_numpy(np.float32)
        good = np.isfinite(X).all(1)
        idx = np.flatnonzero(ok)[good]
        v8 = np.full(len(sp), np.nan, np.float32)
        v8[idx] = deploy.score(model, X[good], xy_of.loc[sp["pid"].to_numpy()[idx]].to_numpy())
        Xt = E.reindex(trn["pid"])[EMB].to_numpy(np.float32)
        okt = np.isfinite(Xt).all(1)
        st = np.full(len(trn), np.nan, np.float32)
        st[okt] = deploy.score(model, Xt[okt], trn[["x", "y"]].to_numpy()[okt])

        keep = np.isin(sp["ref"], CLS) & np.isfinite(P).all(1) & np.isfinite(v8) & sp["efg"].isin(
            trn["efg"].unique()).to_numpy()
        d = sp[keep].reset_index(drop=True)
        y, efg = d["ref"].to_numpy(), d["efg"].to_numpy()
        Pk, v = P[keep], v8[keep]
        S = {"rf_pint_minus_psev": Pk[:, 0] - Pk[:, 2], "rf_pint": Pk[:, 0], "v8": v}
        out = {"n": int(keep.sum()), "n_by_class": d["ref"].value_counts().to_dict(),
               "n_by_efg": d["efg"].value_counts().to_dict(), "model": model.info,
               "rank": {k: metrics(y, s, efg) for k, s in S.items()}}
        # 3-class: RF arg-max vs v8 with per-EFG cuts from the training plots (16_'s map, unweighted)
        rf_pred = np.array(CLS)[np.argmax(Pk, 1)]
        v8_pred = np.empty(len(d), object)
        for g in sorted(set(efg)):
            te = (trn["efg"] == g).to_numpy() & np.isfinite(st)
            c = o10.fit_cuts(st[te], trn["train_class"].to_numpy()[te])
            v8_pred[efg == g] = np.array(CLS)[o10.classify(v[efg == g], c)]
        out["bacc3"] = {"rf_argmax": bacc(y, rf_pred, efg), "v8_cuts": bacc(y, v8_pred, efg)}
        # paired bootstrap over 5 km cells: RF - v8 (mean-over-EFG J and rho3)
        xy = xy_of.loc[d["pid"]].to_numpy()
        cell = pd.factorize(pd.Series(list(zip((xy[:, 0] // CELL).astype(int), (xy[:, 1] // CELL).astype(int)))))[0]
        rng = np.random.default_rng(42)
        members = [np.flatnonzero(cell == c) for c in range(cell.max() + 1)]
        bs = []
        for _ in range(N_BOOT):
            ii = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
            a = metrics(y[ii], S["rf_pint_minus_psev"][ii], efg[ii])["mean"]
            b = metrics(y[ii], v[ii], efg[ii])["mean"]
            bs.append([a[k] - b[k] for k in ("J", "rho3", "auc_int_sev", "auc_int_mod", "auc_mod_sev")])
        bs = np.array(bs)
        out["boot_rf_minus_v8"] = {k: [float(np.percentile(bs[:, j], q)) for q in (2.5, 50, 97.5)]
                                   for j, k in enumerate(("J", "rho3", "auc_int_sev", "auc_int_mod", "auc_mod_sev"))}
        res["years"][str(year)] = out
        print(year, json.dumps({k: {g: {kk: round(vv, 3) for kk, vv in r.items()} for g, r in v_.items()}
                                for k, v_ in out["rank"].items()}, indent=1), flush=True)
        print(year, "bacc3", json.dumps(out["bacc3"]), "\nboot", out["boot_rf_minus_v8"], out["n_by_class"],
              out["n_by_efg"], flush=True)
    (SDIR / "rank_rf_vs_v8.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
