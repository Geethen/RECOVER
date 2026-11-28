"""Per-bioregion and national summaries of the 2022 national DoR run, plus the
old-method comparison at bioregion grain.

Reads  national/data/scores.parquet, thresholds.json, data/bioregions_30m.json,
       code/data/recovery_scores_bio*.parquet (old method, recovering pixels only)
Writes national/data/summary_bioregion.csv, summary_national.json
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
PROJ = CODE.parent
OUT = HERE / "data"
SEED = 42


def block_boot_share(flags: np.ndarray, blocks: np.ndarray, rng: np.random.Generator,
                     n_boot: int = 500) -> tuple[float, float, float]:
    """Share of True with a 95% interval from resampling whole 50 km blocks.

    With fewer than 2 distinct blocks there is nothing to resample (every draw
    would equal the point estimate), so the interval is NaN, not zero-width.
    """
    if len(flags) == 0:
        return np.nan, np.nan, np.nan
    ub, inv = np.unique(blocks, return_inverse=True)
    if len(ub) < 2:
        return float(flags.mean()), np.nan, np.nan
    num = np.bincount(inv, weights=flags.astype(float), minlength=len(ub))
    den = np.bincount(inv, minlength=len(ub)).astype(float)
    draws = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    sh = num[draws].sum(1) / den[draws].sum(1)
    return float(flags.mean()), float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))


def auc(d: pd.DataFrame, col: str) -> float:
    m = d[col].notna() & ((d["role"] == "good") | d["cultivated_test"])
    y = (d.loc[m, "role"] == "good").to_numpy()
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    return float(roc_auc_score(y, d.loc[m, col]))


def main() -> None:
    rng = np.random.default_rng(SEED)
    s = pd.read_parquet(OUT / "scores.parquet")
    # The legend repeats some ids with different names (e.g. 20, 86); keep every
    # distinct non-"None" name so an ambiguous id is visibly ambiguous.
    names: dict[int, list[str]] = {}
    for b in json.loads((PROJ / "data" / "bioregions_30m.json").read_text())["bioregions"]:
        if b["name"] and b["name"] != "None" and b["name"] not in names.get(b["id"], []):
            names.setdefault(b["id"], []).append(b["name"])
    names = {k: " / ".join(v) for k, v in names.items()}

    rows = []
    for b, d in s.groupby("bioregion_id"):
        u = d[d["role"] == "unlabelled"]
        r = {"bioregion_id": int(b), "bioregion": names.get(int(b), str(b)),
             "n_abandoned": len(u), "n_natural_scored": int((d.role == "good").sum()),
             "n_cropland_scored": int(d.cultivated_test.sum())}
        for sc in ("local", "global"):
            col = f"dor_{sc}"
            r[f"auc_{sc}"] = auc(d, col)
            r[f"median_dor_natural_{sc}"] = float(d.loc[d.role == "good", col].median())
            r[f"median_dor_abandoned_{sc}"] = float(u[col].median())
            r[f"median_dor_cropland_{sc}"] = float(d.loc[d.cultivated_test, col].median())
            r[f"threshold_{sc}"] = float(d[f"threshold_{sc}"].median())
            r[f"median_nat_pctl_abandoned_{sc}"] = float(u[f"nat_pctl_{sc}"].median())
            cls = u[f"condition_{sc}"]
            dec = cls.isin(["good_condition", "poor_condition"])
            sh, lo, hi = block_boot_share((cls[dec] == "good_condition").to_numpy(),
                                          u.loc[dec, "block"].to_numpy(), rng=rng)
            r[f"share_good_{sc}"], r[f"share_good_{sc}_lo"], r[f"share_good_{sc}_hi"] = sh, lo, hi
            r[f"n_decided_{sc}"] = int(dec.sum())
        rows.append(r)
    t = pd.DataFrame(rows)

    # Old method: median recovery_score per bioregion (recovering pixels only).
    con = duckdb.connect()
    files = (CODE / "data" / "recovery_scores_bio*.parquet").as_posix()
    old = con.execute(f"""
        SELECT bioregion_id, COUNT(*) AS n_old, MEDIAN(recovery_score) AS old_median_recovery_score
        FROM read_parquet('{files}', union_by_name=true) GROUP BY 1""").df()
    t = t.merge(old, on="bioregion_id", how="left")
    t.to_csv(OUT / "summary_bioregion.csv", index=False)

    # National
    u = s[s.role == "unlabelled"]
    nat = {"n_points_scored": len(s), "n_abandoned": len(u),
           "n_bioregions_scored": int(s.bioregion_id.nunique())}
    for sc in ("local", "global"):
        col = f"dor_{sc}"
        nat[f"auc_pooled_{sc}"] = auc(s, col)
        nat[f"median_dor_{sc}"] = {r: float(s.loc[m, col].median()) for r, m in
                                   [("natural", s.role == "good"), ("abandoned", s.role == "unlabelled"),
                                    ("cropland", s.cultivated_test)]}
        cls = u[f"condition_{sc}"]
        dec = cls.isin(["good_condition", "poor_condition"])
        nat[f"abandoned_class_counts_{sc}"] = cls.value_counts().to_dict()
        sh, lo, hi = block_boot_share((cls[dec] == "good_condition").to_numpy(),
                                      u.loc[dec, "block"].to_numpy(), rng=rng)
        nat[f"share_good_{sc}"] = [sh, lo, hi]
        nat[f"median_nat_pctl_abandoned_{sc}"] = float(u[f"nat_pctl_{sc}"].median())
        ok = t["old_median_recovery_score"].notna() & (t["n_abandoned"] >= 30)
        rho = spearmanr(t.loc[ok, f"median_dor_abandoned_{sc}"], t.loc[ok, "old_median_recovery_score"])
        nat[f"spearman_bioregion_old_vs_new_{sc}"] = {"rho": float(rho.statistic), "p": float(rho.pvalue),
                                                      "n_bioregions": int(ok.sum())}
    nat["auc_by_bioregion_local_range"] = [float(t.auc_local.min()), float(t.auc_local.max())]
    nat["pilot_bioregion_30"] = t[t.bioregion_id == 30].to_dict("records")
    (OUT / "summary_national.json").write_text(json.dumps(nat, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(t[["bioregion_id", "bioregion", "n_abandoned", "auc_local", "auc_global",
             "median_dor_natural_local", "median_dor_abandoned_local", "median_dor_cropland_local",
             "share_good_local", "share_good_global", "median_nat_pctl_abandoned_local",
             "old_median_recovery_score"]].round(3).to_string(index=False))
    print(json.dumps(nat, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
