"""Collect the v8 results into one JSON for the report page (v8/results/report_data.json)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import lib

R = lib.HERE / "results"
KEEP = ["auc_is", "auc_im", "auc_ms", "auc_irest", "rho3", "d_is", "bacc3",
        "auc_int_vs_conv", "auc_sev_vs_conv", "med_intact", "med_moderate", "med_severe", "med_conv",
        "coverage", "n_good", "n_bad"]


def rows(df):
    df = df.copy()
    out = []
    for _, r in df.iterrows():
        d = {"config": r["config"]}
        for k in KEEP:
            if k in r and pd.notna(r[k]):
                d[k] = round(float(r[k]), 4)
        out.append(d)
    return out


def box(v, cls):
    out = {}
    for c in ("intact", "moderate", "severe", "converted"):
        s = v[cls == c]
        s = s[np.isfinite(s)]
        if len(s) < 5:
            continue
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = s[s >= q1 - 1.5 * iqr].min(), s[s <= q3 + 1.5 * iqr].max()
        p5, p95 = np.percentile(s, [5, 95])
        out[c] = {k: round(float(x), 4) for k, x in
                  dict(n=len(s), q1=q1, med=med, q3=q3, lo=lo, hi=hi, p5=p5, p95=p95).items()}
    return out


def main():
    sel = pd.read_parquet(R / "selection_2022.parquet")
    r3 = pd.read_parquet(R / "round3_2022.parquet")
    out = {"selection_2022": rows(sel), "round3": rows(r3)}
    if (R / "selection_mean.parquet").exists():
        out["selection_mean"] = rows(pd.read_parquet(R / "selection_mean.parquet"))
    out["stability"] = pd.concat([pd.read_parquet(R / "stability_plots.parquet"),
                                  pd.read_parquet(R / "stability_national.parquet")]).round(4).to_dict("records")
    out["fewlabels"] = pd.read_parquet(R / "fewlabels.parquet").round(4).to_dict("records")
    out["mapping"] = json.loads((R / "mapping.json").read_text())
    out["folds"] = json.loads((R / "folds_2022.json").read_text())

    # class distributions of the headline scores, rescaled per score so the
    # median severe plot is 0 and the median intact plot is 1 (shape, not units)
    sc = pd.read_parquet(R / "scores_2022.parquet")
    s3 = pd.read_parquet(R / "scores_round3_2022.parquet")
    sc = sc.merge(s3, on="probe", how="left")
    cls = sc["cls"].to_numpy()
    pick = {"DoR, national refs (baseline)": "global|all|conv|dor",
            "Axis, national refs": "global|all|conv|axis",
            "DoR, best label-free refs": "global|stable50&mbadlr50|conv+unstable10|dor",
            "DoR, intact vs severe plots": "oracle_efg|labels|-|dor",
            "LDA line, intact vs severe plots": "oracle_efg|labels|-|lda",
            "Axis line, intact vs severe plots": "oracle_efg|labels|-|axis",
            "Random forest p(intact)": "rf_efg|labels|-|p_intact"}
    dist = {}
    for name, col in pick.items():
        v = sc[col].to_numpy(float)
        lo, hi = np.nanmedian(v[cls == "severe"]), np.nanmedian(v[cls == "intact"])
        dist[name] = {"col": col, "raw": box(v, cls), "scaled": box((v - lo) / (hi - lo), cls)}
    out["distributions"] = dist
    # Cohen's d after a pooled percentile transform: same AUC, shape-free effect size
    from scipy.stats import rankdata
    plots = cls != "converted"
    dpct = {}
    for col in [c for c in sc.columns if "|" in c]:
        v = sc[col].to_numpy(float)[plots]
        ok = np.isfinite(v)
        if ok.sum() < 100:
            continue
        p = np.full(len(v), np.nan)
        p[ok] = rankdata(v[ok]) / ok.sum()
        dpct[col] = round(lib.cohen_d(p[cls[plots] == "intact"], p[cls[plots] == "severe"]), 3)
    out["d_pct"] = dpct
    if (R / "controls_2022.parquet").exists():
        c = pd.read_parquet(R / "controls_2022.parquet")
        g = c.groupby("config")[["auc_is", "rho3", "d_is", "auc_int_vs_conv", "auc_sev_vs_conv"]]
        m, sd, n = g.mean(), g.std(), g.size()
        out["controls"] = [{"config": k, "n_draws": int(n[k]), **{a: round(float(m.loc[k, a]), 4) for a in m.columns},
                            **{a + "_sd": (round(float(sd.loc[k, a]), 4) if n[k] > 1 else None) for a in m.columns}}
                           for k in m.index]
    if (R / "goodbad_bioregions.parquet").exists():
        from scipy.stats import wilcoxon
        gb = pd.read_parquet(R / "goodbad_bioregions.parquet")
        d0 = gb[gb["scorer"] == "dor"]
        p = d0.pivot_table(index="region", columns="rule", values="auc_twcv")
        meta = d0[d0["rule"] == "baseline"].set_index("region")
        nz = lambda v: None if pd.isna(v) else round(float(v), 4)     # noqa: E731
        regions = [{"region": rg, "baseline": nz(p.loc[rg, "baseline"]), "stable25": nz(p.loc[rg, "stable25"]),
                    "unstable10": nz(p.loc[rg, "conv+unstable10"]), "both": nz(p.loc[rg, "stable25+unstable10"]),
                    "both_1721": nz(p.loc[rg, "stable25+unstable10_1721"]),
                    "n_natural": int(meta.loc[rg, "n_natural"]), "n_crop": int(meta.loc[rg, "n_crop"]),
                    "n_aband": int(meta.loc[rg, "n_aband"])} for rg in p.index]
        summ = []
        for (sc, ru), g in gb[gb["rule"] != "baseline"].groupby(["scorer", "rule"]):
            x = g["d_auc_twcv"].dropna()
            summ.append({"scorer": sc, "rule": ru, "median_diff": float(x.median()),
                         "n_better": int((x > 0.0005).sum()), "n_worse": int((x < -0.0005).sum()),
                         "folds_b": int(g["folds_better"].sum()), "folds_w": int(g["folds_worse"].sum()),
                         "p": float(wilcoxon(x).pvalue)})
        out["goodbad"] = {"regions": regions, "summary": summ}
    if (R / "goodbad_bioregions.parquet").exists():
        from scipy.stats import spearmanr
        names = {b["id"]: b["name"] for b in json.loads((lib.HERE.parents[2] / "data" / "bioregions_30m.json")
                                                         .read_text())["bioregions"][::-1]}
        gb = pd.read_parquet(R / "goodbad_bioregions.parquet")
        d0 = gb[gb["scorer"] == "dor"]
        base = d0[d0["rule"] == "baseline"].set_index("region")
        dlt = d0.pivot_table(index="region", columns="rule", values="d_auc_twcv")
        desc = {"n_natural": "Natural points", "n_crop": "Cropland points", "nat_dispersion": "Spread of natural embeddings",
                "nat_iav_med": "Natural inter-annual change (median)", "gate_fail_nat": "Natural points failing the gate",
                "auc_iav_nat_vs_crop": "Stability alone separates natural from cropland (AUC)",
                "rho_T_stability_nat": "Stable naturals score higher on the plain DoR (Spearman)",
                "auc_twcv": "Baseline AUC"}
        out["drivers"] = {"corr": [{"desc": lab, **{ru: round(float(spearmanr(base[k], dlt[ru], nan_policy="omit").statistic), 2)
                                                     for ru in ("stable25+unstable10", "two_stage", "conv+other_near")}}
                                   for k, lab in desc.items()],
                          "regions": [{"region": rg, "name": names.get(int(rg.split("-")[0]), "") + (" (thicket blocks)" if "-" in rg else ""),
                                       "n_natural": int(base.loc[rg, "n_natural"]), "n_crop": int(base.loc[rg, "n_crop"]),
                                       "disp": round(float(base.loc[rg, "nat_dispersion"]), 3),
                                       "both": None if pd.isna(dlt.loc[rg, "stable25+unstable10"]) else round(float(dlt.loc[rg, "stable25+unstable10"]), 4),
                                       "two": round(float(dlt.loc[rg, "two_stage"]), 4),
                                       "other": round(float(dlt.loc[rg, "conv+other_near"]), 4),
                                       "two_other": round(float(dlt.loc[rg, "two_stage_other"]), 4)} for rg in dlt.index]}
    if (R / "other_bioregions_thicket.json").exists():
        out["other_thicket"] = json.loads((R / "other_bioregions_thicket.json").read_text())
    if (R / "other_cores_thicket.json").exists() and (R / "other_cores_national.json").exists():
        th = json.loads((R / "other_cores_thicket.json").read_text())
        na = json.loads((R / "other_cores_national.json").read_text())
        out["other_cores"] = {"thicket": th["scores"], "national": {r["rule"]: r for r in na["summary"]},
                              "thicket_selection": th["selection"]}
    if (R / "niaps_thicket.json").exists() and (R / "niaps_national.json").exists():
        th = json.loads((R / "niaps_thicket.json").read_text())
        na = json.loads((R / "niaps_national.json").read_text())
        out["niaps"] = {"thicket": th["scores"], "diag": th["diag"], "national": {r["rule"]: r for r in na["summary"]}}
    if (R / "sampling.json").exists():
        out["sampling"] = json.loads((R / "sampling.json").read_text())
        if (R / "sampling_ring_subset.json").exists():
            out["sampling_ring"] = json.loads((R / "sampling_ring_subset.json").read_text())
    if (R / "two_stage_thicket.json").exists():
        out["two_stage"] = json.loads((R / "two_stage_thicket.json").read_text())
    (R / "report_data.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote", R / "report_data.json")


if __name__ == "__main__":
    main()
