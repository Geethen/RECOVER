"""DoR vs the SBAPP random forest, both calibrated on the same thicket labels.

The SBAPP thicket model (SBAPP_Stephni/steph.js) is a 300-tree random forest on
the 64 AlphaEarth bands, one model per ecosystem functional group (EFG: arid,
valley, mesic thicket), trained on plots labelled intact / moderate / severe; its
deployed score is p_intact. Here it is re-fitted on exactly the data the DoR gets:

  * RF  : trained on all three classes of the training plots (intact, moderate,
          severe) of its EFG -> p_intact
  * DoR : needs only the two ends -- good refs = intact plots, bad refs = severe
          plots of its EFG; moderate plots are never used for calibration.
          DoR = m_bad / (m_good + m_bad), m = mean cosine distance to the 25
          nearest refs in shrunk-whitened space (whitener fitted per EFG on all
          plots' embeddings, labels unused), as in the national run.
  * DoR, intact vs converted : good = intact plots, bad = the national run's
          converted-land points (SANLC built-up / cropland) in the same blocks --
          i.e. only the good end replaced by thicket labels.
  * DoR, national refs : the national run's own score (natural mask vs converted
          land), no thicket labels at all -- from expert_points_scored.csv.

Validation, 2022 embeddings:
  1. Training plots (n = 2,353), out-of-fold: 10 geographic knndm folds matched to
     the expert-consensus plots (the prediction sample); every model / ref pool is
     rebuilt without the held-out fold.
  2. Expert-consensus plots (independent labels, incl. transformed): models / refs
     from all training plots; consensus plots that coincide (< 30 m) with a
     training plot are dropped.

Output: national/data/aef/thicket/rf_vs_dor.json, rf_vs_dor_points.csv
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline" / "src"))
from condition.folds import knndm_folds                         # noqa: E402
from condition.whiten import fit_whitener                       # noqa: E402

SDIR = HERE / "data" / "aef" / "thicket"
EMB = [f"A{i:02d}" for i in range(64)]
K = 25
SEED = 123
CLS = ["intact", "moderate", "severe"]
ORD = {"transformed": 0, "severe": 1, "moderate": 2, "intact": 3}
COINCIDE_M = 30.0


def load_emb(year: int, pids: set) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(SDIR / f"{year}_*.parquet"))):
        d = pd.read_parquet(f, columns=["point_id"] + EMB)
        parts.append(d[d["point_id"].isin(pids)])
    return pd.concat(parts).drop_duplicates("point_id").set_index("point_id")


def topk_mean_dist(Zq: np.ndarray, Zr: np.ndarray, k: int = K) -> np.ndarray:
    if len(Zr) < k:
        return np.full(len(Zq), np.nan)
    s = Zq @ Zr.T
    top = -np.partition(-s, k - 1, axis=1)[:, :k]
    return (1.0 - top).mean(axis=1)


def dor(Zq, Zgood, Zbad):
    mg, mb = topk_mean_dist(Zq, Zgood), topk_mean_dist(Zq, Zbad)
    return mb / (mg + mb + 1e-12)


def rf_p_intact(X, y, Xq):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=1, max_features="sqrt",
                                bootstrap=True, max_samples=0.632, random_state=SEED, n_jobs=-1)
    rf.fit(X, y)
    return rf.predict_proba(Xq)[:, list(rf.classes_).index("intact")]


def pair_auc(cls, s, hi, lo):
    m = cls.isin([hi, lo]) & s.notna()
    y = (cls[m] == hi).to_numpy()
    if y.sum() < 10 or (~y).sum() < 10:
        return None
    return round(float(roc_auc_score(y, s[m])), 3)


def metrics(cls: pd.Series, s: pd.Series) -> dict:
    m = cls.isin(ORD) & s.notna()
    cls, s = cls[m], s[m]
    three = cls.isin(CLS)
    r = {"n": int(m.sum()),
         "median_by_class": s.groupby(cls).median().round(3).to_dict(),
         "spearman_3class": round(float(spearmanr(s[three], cls[three].map(ORD)).statistic), 3),
         "auc_intact_vs_moderate": pair_auc(cls, s, "intact", "moderate"),
         "auc_moderate_vs_severe": pair_auc(cls, s, "moderate", "severe"),
         "auc_intact_vs_severe": pair_auc(cls, s, "intact", "severe"),
         "auc_intact_vs_rest": None, "auc_thicket_vs_transformed": None}
    y = cls == "intact"
    if three.sum() and y.sum() >= 10:
        r["auc_intact_vs_rest"] = round(float(roc_auc_score(y[three], s[three])), 3)
    if (cls == "transformed").sum() >= 10:
        y = cls != "transformed"
        r["auc_thicket_vs_transformed"] = round(float(roc_auc_score(y, s)), 3)
    return r


def main():
    pts = pd.read_csv(SDIR / "expert_points_scored.csv")
    meta = pd.read_parquet(SDIR / "meta.parquet")
    pts = pts.merge(meta[["pid", "x", "y"]], on="pid", how="left")
    pts["efg"] = pts["efg"].fillna(pts["EFG"])
    tr = pts[pts["train_class"].isin(CLS)].copy()
    co = pts[pts["consensus"].isin(ORD)].copy()
    # converted-land refs of the national run that sit in the thicket blocks
    conv = meta[(meta["kind"] == "national") & (meta["role"] == "bad")]
    E = load_emb(2022, set(tr["pid"]) | set(co["pid"]) | set(conv["pid"]))
    tr = tr[tr["pid"].isin(E.index) & tr["efg"].notna()].reset_index(drop=True)
    co = co[co["pid"].isin(E.index)].reset_index(drop=True)
    conv = conv[conv["pid"].isin(E.index)]
    # consensus plots on top of a training plot are not an independent test
    d, _ = cKDTree(tr[["x", "y"]].to_numpy()).query(co[["x", "y"]].to_numpy())
    n_coinc = int((d < COINCIDE_M).sum())
    co = co[d >= COINCIDE_M].reset_index(drop=True)
    # consensus plots without an EFG get the EFG of their nearest training plot
    _, j = cKDTree(tr[["x", "y"]].to_numpy()).query(co[["x", "y"]].to_numpy())
    co["efg"] = co["efg"].fillna(pd.Series(tr["efg"].to_numpy()[j]))
    print(f"training {len(tr)}  consensus {len(co)} (dropped {n_coinc} coinciding)  "
          f"converted refs {len(conv)}")

    fr = knndm_folds(tr[["x", "y"]].to_numpy(), co[["x", "y"]].to_numpy(), seed=42)
    tr["fold"] = fr.fold
    print("knndm", fr.summary())

    Xtr, Xco, Xcv = (E.loc[tr["pid"], EMB].to_numpy(np.float32),
                     E.loc[co["pid"], EMB].to_numpy(np.float32),
                     E.loc[conv["pid"], EMB].to_numpy(np.float32))
    for c in ("rf", "dor_is", "dor_ic"):
        tr[c] = np.nan
        co[c] = np.nan
    for efg in sorted(tr["efg"].unique()):
        te, ce = (tr["efg"] == efg).to_numpy(), (co["efg"] == efg).to_numpy()
        W = fit_whitener(np.vstack([Xtr[te], Xco[ce]]), seed=SEED)
        Ztr, Zco, Zcv = W(Xtr), W(Xco), W(Xcv)
        y = tr["train_class"].to_numpy()
        # 1. out-of-fold on the training plots
        for f in range(fr.k):
            q = te & (tr["fold"].to_numpy() == f)
            fit = te & (tr["fold"].to_numpy() != f)
            if not q.any():
                continue
            tr.loc[q, "rf"] = rf_p_intact(Xtr[fit], y[fit], Xtr[q])
            tr.loc[q, "dor_is"] = dor(Ztr[q], Ztr[fit & (y == "intact")], Ztr[fit & (y == "severe")])
            tr.loc[q, "dor_ic"] = dor(Ztr[q], Ztr[fit & (y == "intact")], Zcv)
        # 2. consensus plots, models from all training plots of the EFG
        if ce.any():
            co.loc[ce, "rf"] = rf_p_intact(Xtr[te], y[te], Xco[ce])
            co.loc[ce, "dor_is"] = dor(Zco[ce], Ztr[te & (y == "intact")], Ztr[te & (y == "severe")])
            co.loc[ce, "dor_ic"] = dor(Zco[ce], Ztr[te & (y == "intact")], Zcv)
        print(efg, int(te.sum()), int(ce.sum()))

    methods = {"rf": "RF p_intact (3 classes)", "dor_is": "DoR, intact vs severe refs",
               "dor_ic": "DoR, intact vs converted-land refs",
               "dor_local_2022": "DoR, national refs (no thicket labels)"}
    res = {"knndm": fr.summary(), "n_training": len(tr), "n_consensus": len(co),
           "n_consensus_dropped_coinciding": n_coinc, "methods": methods,
           "training_oof": {}, "consensus": {}, "by_efg_training_oof": {}}
    for m in methods:
        res["training_oof"][m] = metrics(tr["train_class"], tr[m])
        res["consensus"][m] = metrics(co["consensus"], co[m])
        res["by_efg_training_oof"][m] = {e: metrics(g["train_class"], g[m])
                                         for e, g in tr.groupby("efg")}
    # box statistics per class (for the report chart)
    box = {}
    for name, d, col in (("training_oof", tr, "train_class"), ("consensus", co, "consensus")):
        for m in methods:
            for c, g in d.groupby(col):
                s = g[m].dropna()
                if len(s) < 5:
                    continue
                q1, med, q3 = np.percentile(s, [25, 50, 75])
                iqr = q3 - q1
                lo, hi = s[s >= q1 - 1.5 * iqr].min(), s[s <= q3 + 1.5 * iqr].max()
                box.setdefault(name, {}).setdefault(m, {})[c] = {
                    "n": int(len(s)), "q1": round(q1, 4), "median": round(med, 4),
                    "q3": round(q3, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    res["box"] = box
    keep = ["pid", "lon", "lat", "efg", "rf", "dor_is", "dor_ic", "dor_local_2022"]
    out = pd.concat([tr.assign(set="training_oof", cls=tr["train_class"], fold=tr["fold"])[keep + ["set", "cls", "fold"]],
                     co.assign(set="consensus", cls=co["consensus"])[keep + ["set", "cls"]]])
    out.to_csv(SDIR / "rf_vs_dor_points.csv", index=False)
    (SDIR / "rf_vs_dor.json").write_text(json.dumps(res, indent=1, default=str))
    for s in ("training_oof", "consensus"):
        print(s)
        print(pd.DataFrame(res[s]).T.drop(columns="median_by_class").to_string())
        print(pd.DataFrame({m: v["median_by_class"] for m, v in res[s].items()}).to_string())
    print(pd.DataFrame({m: {e: v["auc_intact_vs_severe"] for e, v in d.items()}
                        for m, d in res["by_efg_training_oof"].items()}).to_string())


if __name__ == "__main__":
    main()
