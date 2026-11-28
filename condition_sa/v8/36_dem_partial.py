"""Quick test: mute elevation (Copernicus GLO-30 DEM) in the AEF embedding before v8 scoring.
Albany Thicket (bioregion 20) only, 2025 only, against the thicket expert labels (27_expert_years.py design).

Correction ("partialling out"): a ridge model of the unit-normalised 64-d embedding from terrain, fitted on
the bioregion's STABLE NATURALS only (the good pool: what intact land looks like at each elevation), is
subtracted from every point: u' = u - (f(z) - mean f over the fit set). Applied to the bioregion's national
points, the adjacent-bioregion pool (with the target bioregion's model) and the probes; then the deployed
`deploy.build` / `deploy.score` run unchanged (whitener refitted on the corrected points). The adjacent
pool selection ("D10_adj") depends only on pool sizes, not on the embedding, so every arm uses the same
references (asserted).

Arms
  A0  deployed, no correction (reference, re-run here)
  A1  elevation, linear ridge
  A2  elevation, cubic spline (5 knots, linear extrapolation) ridge
  A3  A2 + slope + TPI (990 m), linear
  C1  A2 fitted on ALL naturals + abandoned (negative control: removes elevation-correlated condition too)
  C2  A2 fitted with elevation shuffled within the fit set (null control: cost of a random correction)
  A1c, A2c  A1 / A2 with elevation clamped to the fit set's 1st-99th percentile before the model, so points
      outside the stable naturals' range (most of the adjacent pool: median ~1,050 m vs ~520 m) get the
      correction of the nearest edge instead of an extrapolated one
Metrics: J and class-pair AUCs on the independent expert test points (and the RF training plots), paired
5 km-cell bootstrap vs A0; AUC severe vs transformed; Spearman of DoR with elevation among the bioregion's
stable naturals and all naturals; out-of-fold R2 of the embedding on elevation (stable naturals, 10 km
blocks); label confounding: elevation by class and J of elevation alone used as a score.

Stages (run from code/condition_sa):
  pixi run python v8/36_dem_partial.py points   -> v8/data/dem_points_b20.parquet (pid, lon, lat) for GEE
  <ee python>  v8/36a_dem_covariates.py          -> v8/data/dem_cop30_b20.parquet (pid, elev, elev90, slope, tpi990)
  pixi run python v8/36_dem_partial.py          -> v8/results/dem_partial_2025.json, dem_partial_2025_scores.parquet
"""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer

import deploy
import lib
from lib import EMB
from condition.whiten import unit_rows   # noqa: E402

_s = importlib.util.spec_from_file_location("a1", lib.HERE / "20_autoresearch.py")
a1 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(a1)
B, Y = 20, 2025
ALPHA = 1.0
DEM = lib.HERE / "data" / "dem_cop30_b20.parquet"
PTS = lib.HERE / "data" / "dem_points_b20.parquet"


def probes():
    T = pd.read_parquet(lib.HERE / "data" / "test_points.parquet")[["pid", "consensus", "efg", "x", "y"]].assign(set="test")
    P = pd.read_parquet(lib.HERE / "data" / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
    P = P[P["set"] == "plot"].rename(columns={"cls": "consensus"}).assign(set="train")
    q = pd.concat([T, P], ignore_index=True)
    q["efg"] = q["efg"].fillna("NA")
    return q.merge(pd.read_parquet(lib.HERE / "data" / f"emb_{Y}.parquet"), on="pid", how="inner")


def adj_pids(N, m):
    """pids of the adjacent-bioregion pool of model m (matched on coordinates)."""
    oth = N[(N["role"] == "good") & (N["bioregion_id"] != B)]
    key = pd.MultiIndex.from_arrays([oth["x"].round(3), oth["y"].round(3)])
    xy = m.pools["adj"][1]
    pos = key.get_indexer(pd.MultiIndex.from_arrays([np.round(xy[:, 0], 3), np.round(xy[:, 1], 3)]))
    assert (pos >= 0).all() and key.is_unique
    return oth["pid"].to_numpy()[pos]


def stage_points():
    N = deploy.national(Y)
    m = deploy.build(N, B, Y)
    pids = pd.Index(N.loc[N["bioregion_id"] == B, "pid"]).union(adj_pids(N, m)).union(probes()["pid"])
    v3 = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "lon", "lat"])
    th = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "thicket" / "meta.parquet", columns=["pid", "lon", "lat"])
    p = pd.concat([v3, th], ignore_index=True).drop_duplicates("pid")
    p = p[p["pid"].isin(pids)].dropna().reset_index(drop=True)
    p.to_parquet(PTS, index=False)
    print(f"{len(pids):,} pids needed, {len(p):,} with coordinates -> {PTS}")


def features(arm, D):
    """Design matrix builder for an arm, fitted on the fit-set rows of D (terrain table)."""
    e = D[["elev"]].to_numpy(float)
    if arm == "A1":
        mu, sd = e.mean(0), e.std(0) + 1e-9
        return lambda X: (X[["elev"]].to_numpy(float) - mu) / sd
    spl = SplineTransformer(n_knots=5, degree=3, extrapolation="linear").fit(e)
    if arm in ("A2", "C1", "C2"):
        return lambda X: spl.transform(X[["elev"]].to_numpy(float))
    o = D[["slope", "tpi990"]].to_numpy(float)
    mu, sd = o.mean(0), o.std(0) + 1e-9
    return lambda X: np.hstack([spl.transform(X[["elev"]].to_numpy(float)), (X[["slope", "tpi990"]].to_numpy(float) - mu) / sd])


def corrector(arm, U_fit, D_fit, rng):
    """g(D) = f(z) - mean f over the fit set; subtract from unit embeddings."""
    D_fit = D_fit.copy()
    if arm == "C2":
        D_fit["elev"] = rng.permutation(D_fit["elev"].to_numpy())
    clamp = (lambda D: D) if not arm.endswith("c") else (
        lambda D, lo=np.percentile(D_fit["elev"], 1), hi=np.percentile(D_fit["elev"], 99):
        D.assign(elev=D["elev"].clip(lo, hi)))
    D_fit = clamp(D_fit)
    F0 = features(arm.rstrip("c"), D_fit)
    F = lambda D: F0(clamp(D))   # noqa: E731
    r = Ridge(alpha=ALPHA).fit(F(D_fit), U_fit)
    base = r.predict(F(D_fit)).mean(0)
    return lambda D: (r.predict(F(D)) - base).astype(np.float32)


def oof_r2(U, D, xy):
    """Out-of-fold share of embedding variance explained by elevation (spline), 10 km blocks."""
    g = (np.floor(xy[:, 0] / 10_000) * 1e5 + np.floor(xy[:, 1] / 10_000)).astype(np.int64)
    P = np.zeros_like(U)
    for tr, te in GroupKFold(5).split(U, groups=g):
        P[te] = corrector("A2", U[tr], D.iloc[tr], None)(D.iloc[te]) + U[tr].mean(0)
    return float(1 - ((U - P) ** 2).sum() / ((U - U.mean(0)) ** 2).sum())


def main():
    rng = np.random.default_rng(lib.SEED)
    T = pd.read_parquet(DEM)
    T = T[["pid", "elev", "elev90", "slope", "tpi990"]]
    N0 = deploy.national(Y)
    m0 = deploy.build(N0, B, Y)
    ia = adj_pids(N0, m0)
    Q = probes().merge(T, on="pid", how="left")
    in_b = (N0["bioregion_id"] == B).to_numpy()
    in_a = N0["pid"].isin(ia).to_numpy()
    R = N0.loc[in_b | in_a, ["pid"]].merge(T, on="pid", how="left")
    miss = {"national": int(R["elev"].isna().sum()), "probes": int(Q["elev"].isna().sum())}
    print("missing DEM:", miss, flush=True)
    assert max(miss.values()) <= 0.01 * len(Q), miss
    # missing terrain -> fit-set median (no correction for that point, approximately)
    df = N0[in_b].reset_index(drop=True)
    crop = df["cultivated_test"].to_numpy().astype(bool) & (df["role"].to_numpy() == "bad")
    iav = df["iav"].to_numpy(float)
    good, aband = (df["role"] == "good").to_numpy(), (df["role"] == "unlabelled").to_numpy()
    st = good & (iav <= np.nanquantile(iav[crop], deploy.CUT))
    Db = df[["pid"]].merge(T, on="pid", how="left")
    med = Db.loc[st, ["elev", "elev90", "slope", "tpi990"]].median()
    Db, R, Q = Db.fillna(med), R.fillna(med), Q.fillna(med)
    Ub = unit_rows(df[EMB].to_numpy(np.float32))
    xyb = df[["x", "y"]].to_numpy()

    res = {"bioregion": B, "year": Y, "alpha": ALPHA, "missing_dem": miss, "n_stable": int(st.sum()),
           "n_fit_C1": int((good | aband).sum()), "n_adj": int(len(ia))}
    res["oof_r2_embedding_on_elev_stable"] = oof_r2(Ub[st], Db[st].reset_index(drop=True), xyb[st])
    lab = Q[(Q["set"] == "test") & Q["consensus"].isin(lib.CLS)]
    ev_e = a1.Evaluator(lab["consensus"].to_numpy(), lab["efg"].to_numpy())
    res["label_confounding"] = {
        "elev_median_by_class_efg": lab.groupby(["efg", "consensus"])["elev"].median().round(1).unstack().to_dict(),
        "J_elev_alone": ev_e.J(lab["elev"].to_numpy()), "J_minus_elev_alone": ev_e.J(-lab["elev"].to_numpy())}

    arms, scores = {}, []
    for arm in ("A0", "A1", "A2", "A3", "C1", "C2", "A1c", "A2c"):
        N = N0.copy()
        Uq = unit_rows(Q[EMB].to_numpy(np.float32))
        if arm != "A0":
            fit = st if arm != "C1" else (good | aband)
            g = corrector(arm, Ub[fit], Db[fit].reset_index(drop=True), rng)
            idx = np.flatnonzero(in_b | in_a)
            N.loc[idx, EMB] = unit_rows(N0.loc[idx, EMB].to_numpy(np.float32)) - g(R)
            Uq = Uq - g(Q)
        m = deploy.build(N, B, Y)
        assert set(adj_pids(N, m)) == set(ia), "adjacent pool changed"
        dor = deploy.score(m, Uq, Q[["x", "y"]].to_numpy())
        nat = deploy.score(m, N.loc[in_b, EMB].to_numpy(np.float32), xyb)
        out = {}
        for s in ("test", "train"):
            z = Q["set"].to_numpy() == s
            ev = a1.Evaluator(Q["consensus"].to_numpy()[z], Q["efg"].to_numpy()[z])
            tab = ev.table(dor[z])
            out[s] = {"J": ev.J(dor[z]), **{f"{p[0][:3]}_{p[1][:3]}": float(np.nanmean([tab[(t, p)] for t in a1.TYPES]))
                                           for p in a1.PAIRS}}
        tt = Q["set"].to_numpy() == "test"
        out["test"]["auc_severe_vs_transformed"] = float(a1.auc(dor[tt & (Q["consensus"] == "severe").to_numpy()],
                                                                dor[tt & (Q["consensus"] == "transformed").to_numpy()]))
        el = Db["elev"].to_numpy()
        ok = np.isfinite(nat)
        out["rho_dor_elev_stable"] = float(spearmanr(nat[st & ok], el[st & ok])[0])
        out["rho_dor_elev_naturals"] = float(spearmanr(nat[good & ok], el[good & ok])[0])
        lt = tt & Q["consensus"].isin(lib.CLS).to_numpy()
        out["rho_dor_elev_test_within_class"] = {c: float(spearmanr(dor[lt & (Q["consensus"] == c).to_numpy()],
                                                                     Q["elev"].to_numpy()[lt & (Q["consensus"] == c).to_numpy()])[0])
                                                  for c in lib.CLS}
        out["model"] = {k: v for k, v in m.info.items() if k.startswith("n_")}
        arms[arm] = out
        scores.append(pd.DataFrame({"pid": Q["pid"], "set": Q["set"], "consensus": Q["consensus"], "efg": Q["efg"],
                                    "x": Q["x"], "y": Q["y"], "elev": Q["elev"], "arm": arm, "dor": dor}))
        scores.append(pd.DataFrame({"pid": df["pid"], "set": np.where(st, "stable", np.where(good, "natural", df["role"])),
                                    "consensus": None, "efg": None, "x": df["x"], "y": df["y"], "elev": el,
                                    "arm": arm, "dor": nat}))
        print(arm, json.dumps({"J_test": round(out["test"]["J"], 4), "J_train": round(out["train"]["J"], 4),
                               "sev_tr": round(out["test"]["auc_severe_vs_transformed"], 3),
                               "rho_stable": round(out["rho_dor_elev_stable"], 3),
                               "rho_nat": round(out["rho_dor_elev_naturals"], 3)}), flush=True)
    S = pd.concat(scores, ignore_index=True)
    w = S[(S["set"] == "test") & S["consensus"].isin(lib.CLS)].pivot_table(
        index=["pid", "consensus", "efg", "x", "y"], columns="arm", values="dor").reset_index().dropna()
    for arm in arms:
        if arm != "A0":
            arms[arm]["paired_vs_A0"] = a1.paired_boot(w["consensus"].to_numpy(), w["efg"].to_numpy(),
                                                       w[["x", "y"]].to_numpy(), w[arm].to_numpy(), w["A0"].to_numpy())
            print(arm, "J diff vs A0", arms[arm]["paired_vs_A0"]["all"], flush=True)
    res["arms"] = arms
    S.to_parquet(lib.HERE / "results" / f"dem_partial_{Y}_scores.parquet", index=False)
    (lib.HERE / "results" / f"dem_partial_{Y}.json").write_text(json.dumps(res, indent=1, default=float))
    print("R2 embedding ~ elev (OOF, stable):", round(res["oof_r2_embedding_on_elev_stable"], 4))
    print("label confounding:", json.dumps({k: v for k, v in res["label_confounding"].items() if k.startswith("J")}))


if __name__ == "__main__":
    stage_points() if sys.argv[1:] == ["points"] else main()
