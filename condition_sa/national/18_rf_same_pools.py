"""RF vs deployed v8 when BOTH learn from v8's own data (no condition labels).

16_/17_ pit SBAPP's RF (trained on intact / moderate / severe plots) against v8 (label-free). Here the RF is
instead trained on exactly the reference pools of the deployed Albany Thicket model (deploy.build, bioregion 20,
same year): positives = the stable-natural good pool; negatives = each bad end-member pool (converted land,
adjacent-bioregion naturals >= 10 km from a boundary, core NIAPS). The RF score mirrors v8's three-term DoR:
the mean over the bad pools of p(good) from one balanced 300-tree RF per (good vs that pool).
Variants:
  rfw       features = v8's whitened unit embeddings (the very rows v8's k-NN sees)
  rfr       features = raw 64 AlphaEarth bands (as SBAPP's RF)
  *_x3      pool rows within 3 km of ANY probe (expert sample or training plot) dropped before training,
            v8's 3 km exclusion made global (v8 itself excludes per probe)
Then, as 16_ and 17_: per-EFG cuts fitted on the 2,353 SBAPP training plots (the ONLY label use), the
Olofsson / Stehman stratified OA on SBAPP's expert reference sample (scenario B), and cut-free per-EFG
ranking (AUCs, J, rho3) with a paired 5 km-cell bootstrap against v8. SBAPP's RF is carried along as the
supervised ceiling.
Output: national/data/aef/thicket/rf_same_pools.json
Run: pixi run python national/18_rf_same_pools.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent


def _mod(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


o10, o16, o17 = _mod("o10", "10_olofsson_rf_vs_dor.py"), _mod("o16", "16_olofsson_v8.py"), _mod("o17", "17_rank_rf_vs_v8.py")
sys.path.insert(0, str(HERE.parent / "v8"))
import deploy                                    # noqa: E402

SDIR, CLS, EMB, INV = o10.SDIR, o10.CLS, o10.EMB, o16.INV
EXCL, N_BOOT, CELL = 3000.0, 1000, 5000.0


def pools_raw(N, m):
    """Raw embeddings + xy of every pool of model m, recovered from the pool coordinates."""
    key = pd.Series(np.arange(len(N)), index=pd.MultiIndex.from_arrays([N.x.to_numpy(), N.y.to_numpy()]))
    key = key[~key.index.duplicated()]
    out = {}
    for name, (Z, xy, _) in m.pools.items():
        i = key.reindex(pd.MultiIndex.from_arrays([xy[:, 0], xy[:, 1]])).to_numpy()
        assert np.isfinite(i).all(), name
        out[name] = (N[EMB].to_numpy(np.float32)[i.astype(int)], Z, xy)
    return out


def rf_score(pools, Xq_raw, Zq, xy_probe, raw, excl):
    """Mean over bad pools of p(good) from good-vs-pool RFs."""
    ps, info = [], {}
    keep = {}
    tp = cKDTree(xy_probe)
    for name, (X, Z, xy) in pools.items():
        k = np.ones(len(xy), bool)
        if excl:
            k = tp.query(xy, distance_upper_bound=EXCL)[0] > EXCL
        keep[name] = k
    Xg = (pools["good"][0] if raw else pools["good"][1])[keep["good"]]
    for name in ("conv", "adj", "niaps"):
        if name not in pools:
            continue
        Xb = (pools[name][0] if raw else pools[name][1])[keep[name]]
        X = np.vstack([Xg, Xb])
        y = np.r_[np.ones(len(Xg)), np.zeros(len(Xb))]
        rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=42,
                                    min_samples_leaf=1).fit(X, y)
        ps.append(rf.predict_proba(Xq_raw if raw else Zq)[:, 1])
        info[name] = {"n_good": int(len(Xg)), "n_bad": int(len(Xb))}
    return np.mean(ps, 0).astype(np.float32), info


def main():
    t0 = time.time()
    m = o10._load(o10.SBAPP / "analysis" / "30_area_estimation_round2.py", "sbapp_area_round2")
    pts = m.load_points()
    design = json.loads(m.DESIGN_JSON.read_text())
    areas = {k: float(v) for k, v in design["area_ha"].items()}
    r1, _, _ = m.load_round1_base()
    r2, _ = m.load_round2_rows()
    merged, *_ = m.merge_reference_set(r1, r2)
    empty = "AT15_transformed"
    pool_t = {g: A for g, A in areas.items() if g.endswith("_transformed") and g != empty}
    eps = areas[empty] / sum(pool_t.values())
    areas_fill = {g: (A * (1 + eps) if g in pool_t else A) for g, A in areas.items() if g != empty}

    sp = pd.read_csv(m.POINTS_CSV, encoding="utf-8-sig")
    sp = sp[sp["id"].isin(merged.keys())].reset_index(drop=True)
    meta = pd.read_parquet(SDIR / "meta.parquet")
    ex = meta[meta["kind"] == "expert"]
    pid_of = dict(zip(o10.key(ex["lon"].to_numpy(), ex["lat"].to_numpy()), ex["pid"]))
    sp["pid"] = [pid_of.get(k) for k in o10.key(sp["lon"].to_numpy(), sp["lat"].to_numpy())]
    sp["ref"] = [m.remap_label(merged[int(i)]["label"], o10.MODE) for i in sp["id"]]
    xy_of = meta.drop_duplicates("pid").set_index("pid")[["x", "y"]]
    trn = pd.read_csv(SDIR / "expert_points_scored.csv")
    trn = trn[trn["train_class"].isin(CLS)].merge(meta[["pid", "x", "y"]], on="pid")
    trn["efg"] = trn["efg"].fillna(trn["EFG"])
    ytr = trn["train_class"].to_numpy()

    res = {"years": {}}
    for year in (2025, 2022):
        rf_sb = o10.rf_class(year, sp["lon"].to_numpy(), sp["lat"].to_numpy())
        P_sb = o17.rf_probs(year, sp["lon"].to_numpy(), sp["lat"].to_numpy())
        N = deploy.national(year)
        model = deploy.build(N, 20, year)
        pools = pools_raw(N, model)
        E = o10.load_emb(year, set(trn["pid"]) | set(sp["pid"].dropna()))
        Xt = E.reindex(trn["pid"])[EMB].to_numpy(np.float32)
        okt = np.isfinite(Xt).all(1)
        has = sp["pid"].notna().to_numpy()
        Xs_all = np.full((len(sp), 64), np.nan, np.float32)
        Xs_all[has] = E.reindex(sp.loc[has, "pid"])[EMB].to_numpy(np.float32)
        oks = np.isfinite(Xs_all).all(1)
        xy_s = np.full((len(sp), 2), np.nan)
        xy_s[has] = xy_of.loc[sp.loc[has, "pid"]].to_numpy()
        xy_t = trn[["x", "y"]].to_numpy()
        xy_probe = np.vstack([xy_t[okt], xy_s[oks]])

        # scores: training plots (for cuts) and reference sample
        St, Ss = {}, {}
        st = np.full(len(trn), np.nan, np.float32)
        st[okt] = deploy.score(model, Xt[okt], xy_t[okt])
        ss = np.full(len(sp), np.nan, np.float32)
        ss[oks] = deploy.score(model, Xs_all[oks], xy_s[oks])
        St["v8"], Ss["v8"] = st, ss
        Zt, Zs = model.whiten(Xt[okt]), model.whiten(Xs_all[oks])
        info = {}
        for raw in (False, True):
            for excl in (False, True):
                nm = ("rfr" if raw else "rfw") + ("_x3" if excl else "")
                Xq = np.vstack([Xt[okt], Xs_all[oks]])
                Zq = np.vstack([Zt, Zs])
                s, info[nm] = rf_score(pools, Xq, Zq, xy_probe, raw, excl)
                a, b = np.full(len(trn), np.nan, np.float32), np.full(len(sp), np.nan, np.float32)
                a[okt], b[oks] = s[:okt.sum()], s[okt.sum():]
                St[nm], Ss[nm] = a, b
                print(f"{year} {nm} trained {info[nm]} ({time.time() - t0:.0f}s)", flush=True)

        # 3-class maps with per-EFG cuts from the training plots; Olofsson OA
        out = {"model": model.info, "rf_train": info, "olofsson": {}, "rank": {}, "boot_vs_v8": {}}
        maps = {"rf_sbapp": rf_sb}
        cuts = {}
        for nm in St:
            mp = np.full(len(sp), -99, int)
            mp[rf_sb == -1] = -1
            cuts[nm] = {}
            for efg in sorted(trn["efg"].dropna().unique()):
                te = (trn["efg"] == efg).to_numpy() & np.isfinite(St[nm])
                cuts[nm][efg] = o10.fit_cuts(St[nm][te], ytr[te])
                se = (sp["efg"] == efg).to_numpy() & np.isfinite(Ss[nm]) & (rf_sb != -1)
                mp[se] = o10.classify(Ss[nm][se], cuts[nm][efg])
            maps[nm] = mp
        both = np.logical_and.reduce([mp != -99 for mp in maps.values()])
        for nm, mp in maps.items():
            Pd = {}
            for i, pid in enumerate(sp["id"]):
                if both[i]:
                    p = dict(pts[int(pid)])
                    p["cls2025"] = int(mp[i])
                    Pd[int(pid)] = p
            rows = {k: v for k, v in merged.items() if k in Pd}
            r = o10.summarise(m.run_scenario(rows, Pd, areas_fill, o10.MODE))
            out["olofsson"][nm] = {"oa": r["overall_accuracy"],
                                   "ua": {c: round(v["value"], 3) for c, v in r["users_accuracy"].items()},
                                   "pa": {c: round(v["value"], 3) for c, v in r["producers_accuracy"].items()}}
            if nm != "v8":
                out["olofsson"][nm]["oa_minus_v8"] = o16.paired_oa_diff(m, sp, pts, merged, areas_fill,
                                                                        mp, maps["v8"], both)
        # ranking on natural reference points
        keep = np.isin(sp["ref"], CLS) & np.isfinite(P_sb).all(1) & oks & \
            sp["efg"].isin(trn["efg"].unique()).to_numpy()
        y, efg = sp["ref"].to_numpy()[keep], sp["efg"].to_numpy()[keep]
        S = {"rf_sbapp": (P_sb[:, 0] - P_sb[:, 2])[keep], **{k: v[keep] for k, v in Ss.items()}}
        out["rank"] = {k: o17.metrics(y, s, efg) for k, s in S.items()}
        xy = xy_s[keep]
        cell = pd.factorize(pd.Series(list(zip((xy[:, 0] // CELL).astype(int), (xy[:, 1] // CELL).astype(int)))))[0]
        members = [np.flatnonzero(cell == c) for c in range(cell.max() + 1)]
        rng = np.random.default_rng(42)
        ks = ("J", "rho3", "auc_int_sev", "auc_int_mod", "auc_mod_sev")
        bs = {k: [] for k in S if k != "v8"}
        for _ in range(N_BOOT):
            ii = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
            b = o17.metrics(y[ii], S["v8"][ii], efg[ii])["mean"]
            for k in bs:
                a = o17.metrics(y[ii], S[k][ii], efg[ii])["mean"]
                bs[k].append([a[q] - b[q] for q in ks])
        for k, v in bs.items():
            v = np.array(v)
            out["boot_vs_v8"][k] = {q: [float(np.percentile(v[:, j], p)) for p in (2.5, 50, 97.5)] for j, q in enumerate(ks)}
        res["years"][str(year)] = out
        print(f"\n== {year}")
        for nm, r in out["olofsson"].items():
            d = r.get("oa_minus_v8")
            print(f"{nm:9s} OA {r['oa']['value']:.3f} {np.round(r['oa']['ci95'], 3)}"
                  + (f"  -v8 {d['value']:+.3f} {np.round(d['ci95'], 3)}" if d else "") + f"  UA {r['ua']}")
        print(pd.DataFrame({k: v["mean"] for k, v in out["rank"].items()}).T.round(3).to_string())
        print(pd.DataFrame({k: {g: v[g]["J"] for g in v} for k, v in out["rank"].items()}).T.round(3).to_string())
        for k, v in out["boot_vs_v8"].items():
            print(k, "- v8", {q: np.round(x, 3).tolist() for q, x in v.items()})
    (SDIR / "rf_same_pools.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
