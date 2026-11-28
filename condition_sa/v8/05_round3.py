"""v8 experiment 5 (round 3): a second, natural bad end, and label-free self-training.

Round 1-2 found that natural points with the LEAST inter-annual change make a
better good end, and that adding the MOST variable natural points to the
converted-land bad end helps more than anything else. Here:

  (a) bad end variants: converted + the 10% / 25% most variable natural points,
      or the variable natural points alone (no converted land)
  (b) self-training: start from the best round-2 pools, score every national
      natural point with that DoR (3 km exclusion, no labels), take the top 25%
      as the new good end and converted + the bottom 10% as the new bad end;
      two rounds. Earlier self-training along the natural-vs-converted line
      (iter_top25) collapsed; this one starts from the stability-seeded pools.

Global scope, scorers DoR / axis / LDA. Output: v8/results/round3_2022.parquet
and per-probe scores appended to v8/results/scores_round3_2022.parquet.
"""
from __future__ import annotations

import importlib.util
import time

import numpy as np
import pandas as pd

import lib
from lib import EXCL_M, knn_global

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
OUT = lib.HERE / "results"


def dor_of_naturals(d, gi, Bz, Bxy):
    """Label-free DoR of every national natural point against pools (gi, B),
    each point's own 3 km neighbourhood excluded from both pools."""
    from scipy.spatial import cKDTree
    tg, tb = cKDTree(d.xy_g[gi]), cKDTree(Bxy)
    exg = tg.query_ball_point(d.xy_g, EXCL_M)
    exb = tb.query_ball_point(d.xy_g, EXCL_M)
    mg = knn_global(d.Zg, d.Zg[gi], exg)
    mb = knn_global(d.Zg, Bz, exb)
    return mb / (mg + mb + lib.EPS)


def main():
    d = lib.Data()
    fold = d.folds().fold
    Zq, xyq = d.probes()
    n_plot = len(d.plots)
    s = sel.selection_scores(d)
    top = lambda v, q: np.flatnonzero(v >= np.nanquantile(v, 1 - q))     # noqa: E731
    low = lambda v, q: np.flatnonzero(v <= np.nanquantile(v, q))         # noqa: E731
    Gs = {"stable_top25": top(s["stable"], 0.25),
          "stable50&mbadlr50": np.intersect1d(top(s["stable"], 0.5), top(s["mbad_lr"], 0.5))}
    Bnat = {"unstable10": low(s["stable"], 0.10), "unstable25": low(s["stable"], 0.25)}
    rows, scores = [], {}

    def run(name, gi, Bz, Bxy, meta):
        t = time.time()
        sc = sel.score_config(Zq, xyq, d.Zg[gi], d.xy_g[gi], Bz, Bxy, "global")
        sc.pop("mbad")
        sel.summarise(rows, scores, name, d, n_plot, fold, sc, meta)
        print(f"{name:55s} nG={len(gi):6d} nB={len(Bz):6d} "
              + " ".join(f"{r['scorer']}={r['auc_is']:.3f}/{r['rho3']:.3f}" for r in rows[-3:])
              + f"  {time.time() - t:.0f}s")

    for gname, gi in Gs.items():
        for bname, bi in Bnat.items():
            g = np.setdiff1d(gi, bi)
            run(f"r3|{gname}|conv+{bname}", g, np.vstack([d.Zb, d.Zg[bi]]),
                np.vstack([d.xy_b, d.xy_g[bi]]),
                {"family": "label-free", "scope": "global", "good": gname, "bad": f"conv+{bname}",
                 "n_good": len(g), "n_bad": len(d.Zb) + len(bi)})
            run(f"r3|{gname}|{bname}_only", g, d.Zg[bi], d.xy_g[bi],
                {"family": "label-free", "scope": "global", "good": gname, "bad": f"{bname}_only",
                 "n_good": len(g), "n_bad": len(bi)})

    # (b) self-training from the best round-2 pools
    gi = np.setdiff1d(Gs["stable50&mbadlr50"], Bnat["unstable10"])
    bi = Bnat["unstable10"]
    for it in (1, 2):
        v = dor_of_naturals(d, gi, np.vstack([d.Zb, d.Zg[bi]]), np.vstack([d.xy_b, d.xy_g[bi]]))
        gi_new, bi_new = top(v, 0.25), low(v, 0.10)
        print(f"self-train round {it}: overlap with previous good {len(np.intersect1d(gi, gi_new)) / len(gi_new):.2f}")
        gi, bi = np.setdiff1d(gi_new, bi_new), bi_new
        run(f"r3|selftrain{it}_top25|conv+bottom10", gi, np.vstack([d.Zb, d.Zg[bi]]),
            np.vstack([d.xy_b, d.xy_g[bi]]),
            {"family": "label-free", "scope": "global", "good": f"selftrain{it}_top25",
             "bad": "conv+bottom10", "n_good": len(gi), "n_bad": len(d.Zb) + len(bi)})

    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "round3_2022.parquet", index=False)
    sc = pd.DataFrame(scores)
    sc["probe"] = np.r_[d.plots["pid"].to_numpy(), d.bad["pid"].to_numpy()[d.conv_probe]]
    sc.to_parquet(OUT / "scores_round3_2022.parquet", index=False)
    cols = ["config", "n_good", "n_bad", "auc_is", "auc_im", "auc_ms", "rho3", "d_is", "bacc3",
            "auc_int_vs_conv", "auc_sev_vs_conv"]
    with pd.option_context("display.width", 250):
        print(res.sort_values("rho3", ascending=False)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
