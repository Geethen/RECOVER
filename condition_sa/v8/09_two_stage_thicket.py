"""v8 experiment 9: test the recommendation on the thicket plots.

Recommendation: plain pools (all natural vs converted) decide natural vs
converted; the stability rules rank condition only among points that pass.

  T  transformation score: DoR, all national natural vs converted (01 baseline)
  C  condition score: DoR, stable quarter vs converted + 10% most variable
     natural points (round-3 best), or the variant with variable naturals only
  gate: T >= Youden threshold on bioregion-20 national natural vs cropland
        points (SANLC labels, each point scored with its own 3 km excluded;
        no plot labels anywhere)
  two-stage score O: gated-out points rank below every passing point by T;
        passing points rank by C.

Judged on the 2,353 training plots (class order) AND on 1,500 cropland points
(converted must rank below severe thicket), out of fold as in 01.
Output: v8/results/two_stage_thicket.json
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd

import lib
from lib import metrics

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
spec8 = importlib.util.spec_from_file_location("gb", lib.HERE / "08_good_vs_bad.py")
gb = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(gb)
OUT = lib.HERE / "results"


def main():
    d = lib.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    sc = pd.read_parquet(OUT / "scores_2022.parquet")
    r3 = pd.read_parquet(OUT / "scores_round3_2022.parquet")
    assert (sc["probe"].to_numpy() == r3["probe"].to_numpy()).all()
    T = sc["global|all|conv|dor"].to_numpy(float)
    C = {"stable25 vs conv+unstable10": r3["r3|stable_top25|conv+unstable10|dor"].to_numpy(float),
         "stable25 vs unstable10 only": r3["r3|stable_top25|unstable10_only|dor"].to_numpy(float)}

    # gate threshold from national natural vs cropland points (no plot labels)
    rng = np.random.default_rng(lib.SEED)
    gi = rng.choice(len(d.Zg), min(4000, len(d.Zg)), replace=False)
    ci = np.flatnonzero(d.bad["cultivated_test"].to_numpy().astype(bool))
    ci = np.setdiff1d(ci, d.conv_probe)          # the 1,500 cropland probes stay out of the fit
    Zn = np.vstack([d.Zg[gi], d.Zb[ci]])
    xyn = np.vstack([d.xy_g[gi], d.xy_b[ci]])
    Tn = sel.score_config(Zn, xyn, d.Zg, d.xy_g, d.Zb, d.xy_b, "global", lines=())["dor"]
    yn = np.r_[np.ones(len(gi), bool), np.zeros(len(ci), bool)]
    ok = np.isfinite(Tn)
    thr = gb.youden(Tn[ok], yn[ok])
    print(f"gate threshold {thr:.4f} (natural {len(gi)}, cropland {len(ci)}, "
          f"AUC {gb.wauc(yn, Tn, None):.3f})")

    cls_all = np.r_[d.cls, np.array(["converted"] * (len(T) - n_plot))]
    passed = T >= thr
    res = {"threshold": thr,
           "gated_out_share": {c: float(np.mean(~passed[cls_all == c]))
                               for c in ("intact", "moderate", "severe", "converted")}}

    def evaluate(v):
        m = metrics(d.cls, v[:n_plot], v[n_plot:])
        m["bacc3"] = lib.ordinal_bacc(d.cls, v[:n_plot], fold, xy=d.xy_p)
        return {k: m[k] for k in ("auc_is", "auc_im", "auc_ms", "rho3", "d_is", "bacc3",
                                  "auc_int_vs_conv", "auc_sev_vs_conv")}

    res["T only (current national)"] = evaluate(T)
    for name, c in C.items():
        res[f"C only: {name}"] = evaluate(c)
        O = np.where(passed, 10.0 + np.where(np.isfinite(c), c, T), T)
        res[f"two-stage: gate T, rank by {name}"] = evaluate(O)
    (OUT / "two_stage_thicket.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["gated_out_share"]))
    print(pd.DataFrame({k: v for k, v in res.items() if isinstance(v, dict) and "rho3" in v}).T.round(3).to_string())


if __name__ == "__main__":
    main()
