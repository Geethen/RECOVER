"""Compare the embedding DoR (and trajectory) with expert thicket-condition labels.

Expert data (C:/Users/.../projects/SBAPP_Stephni):
  * analysis/results/expert_labels_all.csv -- every label event, round 1+2, 5 labellers.
    Per point: CONSENSUS = the label most labellers gave among intact / moderate /
    severe / transformed (unsure and nothicket ignored); a tie gives no consensus.
  * training_data_updated_17_07_2026.csv -- the RF model's training labels
    (intact / moderate / severe), kept as a second, separate label set.
  * cls2022 / cls2025 in the expert file -- the supervised RF model's own class at
    each point, used as the benchmark the unsupervised DoR is compared against.

Metrics, per label set, year (2022, 2025, 2017-2025 mean) and scope (local, global):
  * median DoR and natural percentile per class (ordering intact > moderate > severe
    > transformed is the first check)
  * AUC for each adjacent pair and for intact vs not-intact; Spearman with the ordinal
  * share of points the DoR calls good_condition, per class (per-year threshold)
  * the same Spearman for the RF class (cls2022 / cls2025) on the same points
  * trajectory class mix per consensus class (local anchor, 2% natural-null gate)

Output: national/data/aef/thicket/expert_compare.json, expert_points_scored.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
SDIR = HERE / "data" / "aef" / "thicket"
SBAPP = HERE.parents[3] / "SBAPP_Stephni"
ORD = {"transformed": 0, "severe": 1, "moderate": 2, "intact": 3}


def consensus(df: pd.DataFrame) -> pd.DataFrame:
    """Plurality over ALL votes (unsure / nothicket count too); a tie, or a winning
    unsure / nothicket, gives no consensus for that point."""
    d = df.copy()
    d["key"] = d["lon"].round(6).astype(str) + "," + d["lat"].round(6).astype(str)
    cnt = d.groupby(["key", "label"]).size().unstack(fill_value=0)
    top = cnt.max(axis=1)
    winners = cnt.eq(top, axis=0).sum(axis=1)
    win = cnt.idxmax(axis=1)
    out = pd.DataFrame({"consensus": win.where((winners == 1) & win.isin(list(ORD))),
                        "n_labels": cnt.sum(axis=1),
                        "agreement": top / cnt.sum(axis=1)})
    meta = d.groupby("key")[["efg", "cls2022", "cls2025", "vegtype", "mapcode"]].first()
    return out.join(meta).reset_index()


def pair_auc(d, col, hi, lo):
    m = d["cls"].isin([hi, lo]) & d[col].notna()
    y = (d.loc[m, "cls"] == hi).to_numpy()
    if y.sum() < 10 or (~y).sum() < 10:
        return None
    return round(float(roc_auc_score(y, d.loc[m, col])), 3)


def metrics(d: pd.DataFrame, col: str) -> dict:
    d = d[d["cls"].isin(ORD) & d[col].notna()]
    ordv = d["cls"].map(ORD)
    rho = spearmanr(d[col], ordv)
    r = {"n": int(len(d)),
         "n_by_class": d["cls"].value_counts().to_dict(),
         "median_by_class": d.groupby("cls")[col].median().round(3).to_dict(),
         "spearman_vs_ordinal": round(float(rho.statistic), 3),
         "auc_intact_vs_moderate": pair_auc(d, col, "intact", "moderate"),
         "auc_moderate_vs_severe": pair_auc(d, col, "moderate", "severe"),
         "auc_intact_vs_severe": pair_auc(d, col, "intact", "severe"),
         "auc_thicket_vs_transformed": None,
         "auc_intact_vs_rest": None}
    y = d["cls"] != "transformed"
    if y.sum() >= 10 and (~y).sum() >= 10:
        r["auc_thicket_vs_transformed"] = round(float(roc_auc_score(y, d[col])), 3)
    y = d["cls"] == "intact"
    if y.sum() >= 10 and (~y).sum() >= 10:
        r["auc_intact_vs_rest"] = round(float(roc_auc_score(y, d[col])), 3)
    return r


def main():
    meta = pd.read_parquet(SDIR / "meta.parquet")
    sc = pd.read_parquet(SDIR / "point_year_scores.parquet")
    tr = pd.read_parquet(SDIR / "point_trajectory.parquet")
    ex = meta[meta["kind"] == "expert"].copy()
    ex["key"] = ex["lon"].round(6).astype(str) + "," + ex["lat"].round(6).astype(str)

    lab = consensus(pd.read_csv(SBAPP / "analysis" / "results" / "expert_labels_all.csv"))
    trn = pd.read_csv(SBAPP / "training_data_updated_17_07_2026.csv")
    trn["key"] = trn["lon"].round(6).astype(str) + "," + trn["lat"].round(6).astype(str)
    trn = trn.drop_duplicates("key")[["key", "Class", "EFG"]].rename(columns={"Class": "train_class"})

    wide = {}
    for scope in ("local", "global"):
        p = sc.pivot_table(index="pid", columns="year", values=f"dor_{scope}")
        wide[scope] = p
    cond = sc[sc["year"].isin([2022, 2025])].pivot_table(
        index="pid", columns="year", values=["condition_local", "condition_global",
                                             "nat_pctl_local", "nat_pctl_global"], aggfunc="first")
    cond.columns = [f"{a}_{b}" for a, b in cond.columns]
    pts = ex[["pid", "key", "lon", "lat", "bioregion_id"]].copy()
    for scope, p in wide.items():
        pts = pts.merge(p.rename(columns=lambda y: f"dor_{scope}_{y}"), left_on="pid",
                        right_index=True, how="left")
        cols = [f"dor_{scope}_{y}" for y in p.columns]
        pts[f"dor_{scope}_mean"] = pts[cols].mean(axis=1).where(pts[cols].notna().sum(axis=1) >= 6)
    pts = pts.merge(cond, left_on="pid", right_index=True, how="left")
    tl = (tr[tr["anchor"] == "local"][["pid", "trajectory", "sen_slope"]] if len(tr)
          else pd.DataFrame(columns=["pid", "trajectory", "sen_slope"]))
    pts = pts.merge(tl, on="pid", how="left")
    pts = pts.merge(lab, on="key", how="left").merge(trn, on="key", how="left")
    pts.to_csv(SDIR / "expert_points_scored.csv", index=False)

    res = {"n_expert_points_scored": int(pts.filter(like="dor_local_").notna().any(axis=1).sum()),
           "n_with_consensus": int(pts["consensus"].notna().sum()),
           "n_with_training_label": int(pts["train_class"].notna().sum())}
    for set_name, col in (("consensus", "consensus"), ("training", "train_class")):
        d = pts.assign(cls=pts[col])
        block = {}
        for scope in ("local", "global"):
            for yr in ("2022", "2025", "mean"):
                if f"dor_{scope}_{yr}" in d:
                    block[f"{scope}_{yr}"] = metrics(d, f"dor_{scope}_{yr}")
        # verdict share per class (per-year threshold)
        for yr in (2022, 2025):
            for scope in ("local", "global"):
                c = f"condition_{scope}_{yr}"
                if c in d:
                    t = pd.crosstab(d["cls"], d[c], normalize="index").round(3)
                    block[f"verdict_share_{scope}_{yr}"] = t.to_dict(orient="index")
        # RF benchmark on the same points
        for yr in ("2022", "2025"):
            rf = d[f"cls{yr}"].map(ORD) if f"cls{yr}" in d else None
            if rf is not None:
                m = d["cls"].isin(ORD) & rf.notna()
                if m.sum() > 20:
                    block[f"rf_cls{yr}_spearman_vs_ordinal"] = round(float(
                        spearmanr(rf[m], d.loc[m, "cls"].map(ORD)).statistic), 3)
                    block[f"rf_cls{yr}_accuracy"] = round(float(
                        (d.loc[m, f"cls{yr}"] == d.loc[m, "cls"]).mean()), 3)
                    block[f"rf_cls{yr}_n"] = int(m.sum())
        block["trajectory_mix_local"] = pd.crosstab(d["cls"], d["trajectory"],
                                                    normalize="index").round(3).to_dict(orient="index")
        block["by_efg_local_2022"] = {efg: metrics(g, "dor_local_2022")
                                      for efg, g in d.groupby(d["efg"].fillna(d["EFG"]))
                                      if g["cls"].isin(ORD).sum() >= 30}
        res[set_name] = block
    (SDIR / "expert_compare.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                              if kk in ("local_2022", "local_2025",
                                                                        "rf_cls2022_spearman_vs_ordinal",
                                                                        "rf_cls2025_spearman_vs_ordinal",
                                                                        "trajectory_mix_local")})
                      for k, v in res.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
