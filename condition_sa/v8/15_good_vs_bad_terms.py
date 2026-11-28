"""v8 experiment 15: which end of the DoR limits the thicket ranking -- m_good or m_bad?

DoR = m_bad / (m_good + m_bad). Split it into its two terms and score the 2,353
thicket training plots with each alone:

  -m_good   closeness to the good references (high = more intact-like)
   m_bad    distance from the bad references (high = more intact-like)
   DoR      both (the current score)

For two pool settings (as 11_frozen_test.py F1 and F2, no plot labels used):
  base    all natural vs converted
  stable  stable quarter (least inter-annual change, minus the 10% most variable)
          vs converted + the 10% most variable naturals
Also k = 1 (nearest single reference) next to the k = 25 mean.

AUC pairs per thicket type (EFG): intact vs severe, intact vs moderate, moderate vs
severe; Spearman with the class order; median of each term per class. 3 km exclusion
around every plot in every pool. The plots are not part of any pool, so there is no
fold structure to respect; intervals are 1,000 bootstraps of 5 km cells.

Run:  pixi run python v8/15_good_vs_bad_terms.py
Output: v8/results/good_vs_bad_terms.json, .parquet
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import lib
from lib import EPS, EXCL_M, knn_global

OUT = lib.HERE / "results"
PAIRS = {"int_vs_sev": ("intact", "severe"), "int_vs_mod": ("intact", "moderate"),
         "mod_vs_sev": ("moderate", "severe")}
CELL_M = 5_000.0


def terms(Zq, xyq, Zg, xyg, Zb, xyb, k):
    exg = cKDTree(xyg).query_ball_point(xyq, EXCL_M)
    exb = cKDTree(xyb).query_ball_point(xyq, EXCL_M)
    mg = knn_global(Zq, Zg, exg, k=k)
    mb = knn_global(Zq, Zb, exb, k=k)
    return mg, mb


def auc_rank(pos, neg):
    """AUC by ranks, NaN-safe."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan
    a = np.r_[pos, neg]
    r = pd.Series(a).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_pair(cls, s, a, b):
    return auc_rank(s[cls == a], s[cls == b])


def boot_ci(cls, s, cells, a, b, n=1000, seed=lib.SEED):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cells, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(u))]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(u), len(u))
        ii = np.concatenate([idx[j] for j in pick])
        out.append(auc_pair(cls[ii], s[ii], a, b))
    out = np.array(out)
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def main():
    d = lib.Data()
    n = len(d.plots)
    st = -d.good["iav"].to_numpy()
    g25 = np.flatnonzero(st >= np.nanquantile(st, 0.75))
    u10 = np.flatnonzero(st <= np.nanquantile(st, 0.10))
    gs = np.setdiff1d(g25, u10)
    settings = {
        "base": (d.Zg, d.xy_g, d.Zb, d.xy_b),
        "stable": (d.Zg[gs], d.xy_g[gs], np.vstack([d.Zb, d.Zg[u10]]),
                   np.vstack([d.xy_b, d.xy_g[u10]])),
    }
    cls, efg = d.cls, d.efg
    cells = (np.floor(d.xy_p[:, 0] / CELL_M).astype(np.int64) * 100_000
             + np.floor(d.xy_p[:, 1] / CELL_M).astype(np.int64))
    groups = {"all thicket": np.ones(n, bool)} | {e: efg == e for e in sorted(set(efg))}

    rows, cols = [], {}
    for sname, (Zg, xyg, Zb, xyb) in settings.items():
        for k in (25, 1):
            mg, mb = terms(d.Zp, d.xy_p, Zg, xyg, Zb, xyb, k)
            dor = mb / (mg + mb + EPS)
            sc = {"-m_good": -mg, "m_bad": mb, "DoR": dor}
            for tname, v in sc.items():
                cols[f"{sname}|k{k}|{tname}"] = v
            for gname, gm in groups.items():
                for tname, v in sc.items():
                    r = {"pools": sname, "k": k, "group": gname, "score": tname, "n": int(gm.sum())}
                    for pn, (a, b) in PAIRS.items():
                        r[pn] = auc_pair(cls[gm], v[gm], a, b)
                    ok = gm & np.isfinite(v)
                    r["rho3"] = float(spearmanr(v[ok], [lib.ORD[c] for c in cls[ok]]).statistic)
                    if k == 25:
                        r["int_vs_sev_ci"] = boot_ci(cls[gm], v[gm], cells[gm], "intact", "severe")
                    rows.append(r)
            # class medians of each term
            for gname, gm in groups.items():
                for c in lib.CLS:
                    m = gm & (cls == c)
                    rows.append({"pools": sname, "k": k, "group": gname, "score": "median_by_class",
                                 "class": c, "m_good": float(np.nanmedian(mg[m])),
                                 "m_bad": float(np.nanmedian(mb[m])), "n": int(m.sum())})
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "good_vs_bad_terms.parquet", index=False)
    (OUT / "good_vs_bad_terms.json").write_text(json.dumps(rows, indent=1))
    pd.DataFrame(cols).assign(cls=cls, efg=efg).to_parquet(OUT / "good_vs_bad_terms_scores.parquet")

    # parity with the stored DoR
    sc = pd.read_parquet(OUT / "scores_2022.parquet")
    chk = sc[sc["cls"] != "converted"]["global|all|conv|dor"].to_numpy(float)
    print("parity with scores_2022 global|all|conv|dor (max abs diff):",
          float(np.nanmax(np.abs(chk[:n] - cols["base|k25|DoR"]))) if len(chk) >= n else "length mismatch")

    pd.set_option("display.width", 250)
    sco = res[res["score"] != "median_by_class"].copy()
    sco["ci"] = sco["int_vs_sev_ci"].apply(lambda c: f"[{c[0]:.2f},{c[1]:.2f}]" if isinstance(c, list) else "")
    for (p, k), g in sco.groupby(["pools", "k"]):
        print(f"\n=== pools {p}, k={k} ===")
        print(g.pivot_table(index="group", columns="score",
                            values=["int_vs_sev", "int_vs_mod", "mod_vs_sev", "rho3"]).round(3).to_string())
        if k == 25:
            print(g.pivot(index="group", columns="score", values="ci").to_string())
    print("\nmedians by class (k=25):")
    med = res[(res["score"] == "median_by_class") & (res["k"] == 25)]
    print(med.pivot_table(index=["pools", "group"], columns="class", values=["m_good", "m_bad"]).round(3).to_string())


if __name__ == "__main__":
    main()
