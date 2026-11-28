"""v8 experiment 5b: controls asked for by the round-2 reviews.

(a) Matched random pools. Is the stable quarter better because it is STABLE, or
    because it is a smaller / differently placed pool? Each stable / unstable
    selection is replaced by random natural points of the same size drawn from
    the same 10 km cells in the same numbers (10 draws).
(b) No future information. For a 2022 assessment the stability rule may only
    use 2017-2021 (or 2017-2022); the headline used 2017-2025.
(c) Drought response. DoR in a joint space of the 2017-2025 mean embedding and
    the 2019 -> 2022 change vector (agy's suggestion), with the best pools.
(d) Two axes. Condition axis = stable quarter vs the 10% most variable natural
    points (no converted land); transformation axis = all natural vs converted.
    Reported separately and as min(percentiles), so a point must look natural
    on both to score high.

Output: v8/results/controls_2022.parquet (+ per-draw rows).
"""
from __future__ import annotations

import importlib.util
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import lib
from lib import metrics

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
OUT = lib.HERE / "results"
DRAWS = 10
CELL_M = 10_000


def matched_random(d, idx, rng):
    """Random natural points, same count per 10 km cell as `idx`."""
    cell = (np.floor(d.xy_g[:, 0] / CELL_M).astype(np.int64) * 100_000
            + np.floor(d.xy_g[:, 1] / CELL_M).astype(np.int64))
    want = pd.Series(cell[idx]).value_counts()
    out = []
    for c, n in want.items():
        pool = np.flatnonzero(cell == c)
        out.append(rng.choice(pool, min(n, len(pool)), replace=False))
    return np.sort(np.concatenate(out))


def pct(v):
    v = np.asarray(v, float)
    r = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    r[ok] = rankdata(v[ok]) / ok.sum()
    return r


def main():
    d = lib.Data()
    fold = d.folds().fold
    Zq, xyq = d.probes()
    n_plot = len(d.plots)
    s = sel.selection_scores(d)
    top = lambda v, q: np.flatnonzero(v >= np.nanquantile(v, 1 - q))     # noqa: E731
    low = lambda v, q: np.flatnonzero(v <= np.nanquantile(v, q))         # noqa: E731
    rows = []

    def run(name, gi, bnat, meta, Zq_=Zq, Zg=None, Zb=None, lines=("lda",)):
        Zg = d.Zg if Zg is None else Zg
        Zb = d.Zb if Zb is None else Zb
        gi = np.setdiff1d(gi, bnat) if bnat is not None and len(bnat) else gi
        bxy = d.xy_b if len(Zb) == len(d.xy_b) else np.zeros((0, 2))
        if bnat is None:
            Bz, Bxy = Zb, bxy
        else:
            Bz, Bxy = np.vstack([Zb, Zg[bnat]]), np.vstack([bxy, d.xy_g[bnat]])
        sc = sel.score_config(Zq_, xyq, Zg[gi], d.xy_g[gi], Bz, Bxy, "global", lines=lines)
        sc.pop("mbad")
        out = {}
        for k, v in sc.items():
            r = metrics(d.cls, v[:n_plot], v[n_plot:])
            r.update(meta, scorer=k, config=f"{name}|{k}", n_good=len(gi), n_bad=len(Bz))
            rows.append(r)
            out[k] = v
        return out

    t = time.time()
    # (a) matched random controls
    G_st = top(s["stable"], 0.25)
    B_un = low(s["stable"], 0.10)
    run("ctl|stable25|conv", G_st, None, {"exp": "a", "draw": -1})
    run("ctl|all|conv+unstable10", np.arange(len(d.Zg)), B_un, {"exp": "a", "draw": -1})
    run("ctl|stable25|conv+unstable10", G_st, B_un, {"exp": "a", "draw": -1})
    for r_ in range(DRAWS):
        rng = np.random.default_rng(700 + r_)
        Gr, Br = matched_random(d, G_st, rng), matched_random(d, B_un, rng)
        run("ctl|random_matched25|conv", Gr, None, {"exp": "a", "draw": r_})
        run("ctl|all|conv+random_matched10", np.arange(len(d.Zg)), Br, {"exp": "a", "draw": r_})
        run("ctl|random_matched25|conv+random_matched10", Gr, Br, {"exp": "a", "draw": r_})
    print(f"(a) done {time.time() - t:.0f}s")

    # (b) stability from past years only
    P = d.good
    for col in ("iav_1721", "iav_1722", "iav"):
        if col not in P:
            print("missing", col)
            continue
        v = -P[col].to_numpy()
        run(f"ctl|{col}_top25|conv", top(v, 0.25), None, {"exp": "b", "draw": -1})
        run(f"ctl|{col}_top25|conv+{col}_bottom10", top(v, 0.25), low(v, 0.10), {"exp": "b", "draw": -1})
    print(f"(b) done {time.time() - t:.0f}s")

    # (c) joint space: 2017-2025 mean + 2019->2022 change vector
    Y19 = [f"Y19_{i:02d}" for i in range(64)]
    if all(c in d.P for c in Y19):
        def joint(df):
            M = lib.unit(df[lib.MEMB].to_numpy(np.float32))
            dlt = lib.unit(df[lib.EMB].to_numpy(np.float32)) - df[Y19].to_numpy(np.float32)
            return np.hstack([M, dlt])
        dom = d.P[(d.P["set"] == "national") & d.P["role"].isin(["good", "unlabelled"])]
        from condition.whiten import fit_whitener
        W = fit_whitener(joint(dom), seed=lib.SEED)
        Zg, Zb = W(joint(d.good)), W(joint(d.bad))
        Zq_ = np.vstack([W(joint(d.plots)), Zb[d.conv_probe]])
        run("ctl|joint_mean+d1922|all|conv", np.arange(len(Zg)), None, {"exp": "c", "draw": -1}, Zq_, Zg, Zb)
        run("ctl|joint_mean+d1922|stable25|conv+unstable10", G_st, B_un, {"exp": "c", "draw": -1}, Zq_, Zg, Zb)
        print(f"(c) done {time.time() - t:.0f}s")
    else:
        print("no Y19 columns: (c) skipped")

    # (d) two axes
    cond = run("ctl|condition_axis|stable25_vs_unstable10", G_st, B_un, {"exp": "d", "draw": -1},
               Zb=np.zeros((0, 64), np.float32))
    trans = run("ctl|transformation_axis|all_vs_conv", np.arange(len(d.Zg)), None, {"exp": "d", "draw": -1})
    for k in ("dor", "lda"):
        v = np.minimum(pct(cond[k]), pct(trans[k]))
        r = metrics(d.cls, v[:n_plot], v[n_plot:])
        r.update({"exp": "d", "draw": -1}, scorer=k, config=f"ctl|min(condition,transformation)|{k}")
        rows.append(r)
    print(f"(d) done {time.time() - t:.0f}s")

    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "controls_2022.parquet", index=False)
    agg = (res.assign(base=res["config"]).groupby("base")
           [["auc_is", "auc_im", "auc_ms", "rho3", "d_is", "auc_int_vs_conv", "auc_sev_vs_conv"]]
           .agg(["mean", "std"]))
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
