"""Compares the expert-point ranking (M) with the sub-objectives of the tuning search across its parameter settings.

Question: the expert classification points exist only in Albany Thicket, and the optimisation never reads them.
Do settings that score higher on the sub-objectives (training-plot M, transformed AUC, invaded AUC, adjacent AUC,
decisive share) also give a higher M on the expert test points? One row per distinct setting of the nested search
trials (shared start settings + the proposals of the five outer folds).

Expert M: the thicket (bioregion 20) model of the setting, built as workflow/tuning/evaluator.plots_J builds it
(full 2022 sample, same whitener, stability cut, old-field rule, adjacent pool, invaded pool, power-mean
combination, geo_s rule), scores the 1,832 expert intact / moderate / severe points; M = mean over the three
thicket types of the three class-pair AUCs (unweighted, as common/expert_metrics.Evaluator.J). The pairwise
AUCs are also stored.
Training-plot M ("J"): the same model on all 2,353 SBAPP plots, unweighted. The weighted all-plot value is not
reported, because the per-plot weights (TWCV) are defined for the search/outer/inner splits only. Check: J on the
search plots recomputed here must equal the logged J_search_2022 of the trial.
Other sub-objectives: read from the trial record (every record holds all 30 bioregions): medians over
bioregions excluding bioregion 20 (the thicket), so that they are independent of the thicket labels, and
including it.
With --deployed the deployed setting (scorer.CONFIG "v3_k25") is evaluated in the same table, to mark it in the
figure (it is not part of the correlations). With --summary the correlations are computed.

Inputs: trial logs results/tuning/nested_v3/shared.jsonl and fold0-4.jsonl (workflow/tuning/nested_search.py),
  data/points/test_points.parquet, emb_2022.parquet.
Outputs: results/tuning/nested_v3/expert_corr.jsonl (resumable), expert_corr_deployed.json,
  expert_corr_table.csv and expert_corr_summary.json (from --summary).
Run: pixi run python workflow/evaluation/expert_vs_objectives.py [--deployed | --summary]
"""
from __future__ import annotations

import paths
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(paths.WORKFLOW / "tuning"))
import evaluator as nv  # noqa: E402
from evaluator import (Pool, Ctx, combine_p, n_geo, geo_knn, s1, shared, dor, auc, wrows, whitener,  # noqa: E402
                            unit_rows, EMB, YEAR)

RUN = paths.TUNING / "nested_v3"
OUT = RUN / "expert_corr.jsonl"
KEYS = ["k", "shrink", "cut", "old_km", "p", "adj_km", "geo_s"]


def key_of(P):
    return json.dumps({k: round(float(P[k]), 4) for k in KEYS}, sort_keys=True)


def load_settings():
    seen, out = {}, []
    for f in [RUN / "shared.jsonl"] + [RUN / f"fold{i}.jsonl" for i in range(5)]:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "plots" not in r or "regions" not in r:
                continue
            kk = key_of(r["params"])
            if kk in seen:
                continue
            seen[kk] = f.name
            out.append(r)
    return out


def probes(C):
    T = pd.read_parquet(paths.POINTS / "test_points.parquet", columns=["pid", "consensus", "efg", "x", "y"])
    T = T[T["consensus"].isin(["intact", "moderate", "severe"])].copy()
    T["efg"] = T["efg"].fillna("NA")
    q = T.merge(pd.read_parquet(paths.POINTS / f"emb_{YEAR}.parquet"), on="pid", how="inner")
    return {"Xu": unit_rows(q[EMB].to_numpy(np.float32)), "xy": q[["x", "y"]].to_numpy(),
            "cls": q["consensus"].to_numpy(), "efg": q["efg"].to_numpy()}


def thicket_model(C, P):
    """The bioregion-20 pools and whitener of workflow/tuning/evaluator.plots_J for setting P."""
    MIN_STABLE, MIN_NIAPS, MIN_BUILT = nv.SIZES[P.get("min_sizes", "new")]
    k = int(P["k"])
    Y = C.Y[YEAR]
    r = np.flatnonzero(Y.bid == 20)
    role = Y.role[r]
    crop = Y.crop_flag[r] & (role == "bad")
    good, bad = role == "good", role == "bad"
    w = whitener(C.full20[YEAR], float(P["shrink"]))
    iav, xy = Y.iav[r], Y.xy[r]
    st = good & (iav <= np.nanquantile(iav[crop], P["cut"])) & s1.far_rule(Y.d_old[r], P["old_km"])
    if P.get("no_inv_ref"):
        st &= ~Y.inv_any[r]
    core = Y.core[r]
    Z = wrows(Y.Xu[r], w)
    oth = Y.others(20)
    ia = Y.adj_select(20, oth, P["adj_km"], np.random.default_rng([shared.SEED, 20]))
    pools = {"good": (Z[st], xy[st]), "conv": (Z[bad], xy[bad])}
    if len(ia) >= k:
        pools["adj"] = (wrows(Y.Xu[oth[ia]], w), Y.xy[oth[ia]])
    if core.sum() >= MIN_NIAPS:
        pools["niaps"] = (Z[core], xy[core])
    return pools, w


def score(pools, w, P, q):
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    Zq, xq = wrows(q["Xu"], w), q["xy"]

    def m(t):
        Zr, xr = pools[t]
        n = n_geo(P, k, len(Zr)) if t in ("good", "conv") else None
        if n is None:
            return s1.knn_mean(Zq, xq, Zr, xr, k, excl)
        return geo_knn(Pool(Zr, xr), Zq, xq, k, excl, n)
    mG = m("good")
    return combine_p([dor(mG, m(t)) for t in ("conv", "adj", "niaps") if t in pools], P["p"])


def m_table(s, cls, efg):
    """M and the pairwise AUCs: mean over thicket types of each class-pair AUC; M = mean of all nine."""
    tab = {}
    for t in s1.TYPES:
        for a, b in s1.PAIRS:
            tab[(t, a, b)] = auc(s[(efg == t) & (cls == a)], s[(efg == t) & (cls == b)])
    out = {"M": float(np.nanmean(list(tab.values())))}
    for a, b in s1.PAIRS:
        out[f"{a[:3]}_{b[:3]}"] = float(np.nanmean([tab[(t, a, b)] for t in s1.TYPES]))
    for t in s1.TYPES:
        out[t] = float(np.nanmean([tab[(t, a, b)] for a, b in s1.PAIRS]))
    return out


def run():
    C = Ctx()
    ex = probes(C)
    S = load_settings()
    done = set()
    if OUT.exists():
        done = {json.loads(x)["key"] for x in OUT.read_text().splitlines() if x.strip()}
    print(f"{len(S)} distinct settings, {len(done)} done; expert probes {len(ex['cls'])}", flush=True)
    q = C.plots[YEAR]
    t0 = time.time()
    for i, r in enumerate(S):
        P = {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "p": -10.0, "adj_km": 10.0, "geo_s": 1.0,
             **r["params"], "excl_km": 3.0}
        kk = key_of(P)
        if kk in done:
            continue
        pools, w = thicket_model(C, P)
        se = score(pools, w, P, ex)
        sp = score(pools, w, P, q)
        rec = {"key": kk, "params": P,
               "expert": m_table(se, ex["cls"], ex["efg"]),
               "plots_all": m_table(sp, q["cls"], q["efg"]),
               "plots_search": m_table(sp[~q["hold"]], q["cls"][~q["hold"]], q["efg"][~q["hold"]]),
               "logged_J_search": r["plots"]["J_search_2022"],
               "expert_scored": float(np.isfinite(se).mean()),
               "regions": [{c: x.get(c) for c in ("bioregion", "auc_tr", "auc_inv", "auc_inv_w", "auc_adj", "dec", "reportable")}
                           for x in r["regions"]]}
        with OUT.open("a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        print(f"[{i + 1}/{len(S)}] k={P['k']} M_expert={rec['expert']['M']:.3f} J_search={rec['plots_search']['M']:.4f} "
              f"(logged {rec['logged_J_search']:.4f}) {time.time() - t0:.0f}s", flush=True)


def deployed():
    """The deployed setting (scorer.CONFIG v3_k25) in the same table: expert M, plot M and the sub-objectives from a
    full evaluation of all bioregions with the tuning evaluator (to mark it in the figure; not in the correlations)."""
    C = Ctx()
    ex = probes(C)
    P = {"k": 25, "shrink": 0.625, "cut": 0.05, "old_km": 2.0, "p": -10.0, "adj_km": 28.5, "geo_s": 1.0, "excl_km": 3.0,
         "no_inv_ref": True}
    res = nv.evaluate(dict(P), C)
    pools, w = thicket_model(C, res["params"])
    q = C.plots[YEAR]
    rec = {"key": "deployed", "params": res["params"],
           "expert": m_table(score(pools, w, res["params"], ex), ex["cls"], ex["efg"]),
           "plots_all": m_table(score(pools, w, res["params"], q), q["cls"], q["efg"]),
           "regions": [{c: x.get(c) for c in ("bioregion", "auc_tr", "auc_inv", "auc_inv_w", "auc_adj", "dec", "reportable")}
                       for x in res["regions"]]}
    (RUN / "expert_corr_deployed.json").write_text(json.dumps(rec, default=float, indent=1))
    reg = pd.DataFrame(rec["regions"])
    reg = reg[reg.bioregion != 20]
    print({"M_expert": rec["expert"]["M"], "M_plot": rec["plots_all"]["M"],
           **{c: float(reg[c].dropna().median()) for c in ("auc_tr", "auc_inv_w", "auc_adj", "dec")}})


def summary():
    from scipy.stats import spearmanr, pearsonr
    R = [json.loads(x) for x in OUT.read_text().splitlines() if x.strip()]
    rows = []
    for r in R:
        reg = pd.DataFrame(r["regions"])
        d = {"M_expert": r["expert"]["M"], "M_plot": r["plots_all"]["M"], "M_plot_search": r["plots_search"]["M"],
             "logged_J": r["logged_J_search"],
             "exp_int_sev": r["expert"]["int_sev"], "exp_int_mod": r["expert"]["int_mod"], "exp_mod_sev": r["expert"]["mod_sev"]}
        for tag, sub in (("", reg[reg.bioregion != 20]), ("_all", reg)):
            for c in ("auc_tr", "auc_inv", "auc_inv_w", "auc_adj", "dec"):
                v = sub[c].dropna()
                d[c + tag] = float(v.median()) if len(v) else np.nan
        rows.append(d)
    D = pd.DataFrame(rows)
    D.to_csv(RUN / "expert_corr_table.csv", index=False)
    out = {"n_settings": len(D), "M_expert_range": [float(D.M_expert.min()), float(D.M_expert.max())],
           "M_expert_sd": float(D.M_expert.std()), "check_J_max_abs_diff": float((D.M_plot_search - D.logged_J).abs().max()),
           "corr": {}}
    rng = np.random.default_rng(1)
    for c in ("M_plot", "auc_tr", "auc_inv", "auc_inv_w", "auc_adj", "dec", "auc_tr_all", "auc_inv_all", "auc_inv_w_all",
              "auc_adj_all", "dec_all"):
        ok = D[["M_expert", c]].dropna()
        rho = spearmanr(ok.M_expert, ok[c]).statistic
        pr = pearsonr(ok.M_expert, ok[c]).statistic
        bs = []
        for _ in range(2000):
            ii = rng.integers(0, len(ok), len(ok))
            bs.append(spearmanr(ok.M_expert.to_numpy()[ii], ok[c].to_numpy()[ii]).statistic)
        out["corr"][c] = {"n": len(ok), "spearman": float(rho), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "pearson": float(pr), "range": [float(ok[c].min()), float(ok[c].max())]}
    (RUN / "expert_corr_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    (summary() if "--summary" in sys.argv else deployed() if "--deployed" in sys.argv else run())
