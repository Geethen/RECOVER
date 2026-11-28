"""v8 experiment 21: second search round, a wider but still label-free design space.

Round 1 (20_autoresearch.py) found F2 (stable quarter vs converted + 10% most variable
naturals) already at the ceiling of {good variant x end-members x aggregation}: richer,
ecologically broader bad ends only matched it. Round 2 opens the knobs round 1 fixed:
  stability measure   iav, iav_detr (trend removed), iav_1721, iav_1722, maxjump, d1922
  good quantile       0.15 / 0.25 / 0.35 / 0.5 of the least variable naturals (or all)
  unstable fraction   0 / 5 / 10 / 20% most variable naturals as a bad end (same measure)
  k                   10 / 25 / 50 nearest references
  end-members         converted (always); core NIAPS, abandoned land, other-bioregion
                      naturals (any depth / >= 10 km / adjacent >= 10 km), cropland and
                      built-up as separate weighted members
  aggregation         pooled | weighted mean of the end-member DoRs
Same protocol and objective as round 1: 6,000 random designs, nested over the 10
geographic folds, one look at the expert test points for the final picks, cell-bootstrap
differences against F1 and F2. Nothing here uses the test points to choose.
Output: v8/results/autoresearch2.json, autoresearch2_candidates.parquet
Run:    pixi run python v8/21_autoresearch2.py
"""
from __future__ import annotations

import importlib.util
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import lib
from lib import EMB

OUT = lib.HERE / "results"
N_CAND, SEED = 6000, 11
METRICS = ["iav", "iav_detr", "iav_1721", "iav_1722", "maxjump", "d1922"]
QG = [0.15, 0.25, 0.35, 0.5]
UF = [0.05, 0.10, 0.20]
KS = [10, 25, 50]
KMAX = 50


def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


a1 = load("20_autoresearch.py", "a1")
oc, dor = a1.oc, a1.dor
TYPES, PAIRS, Evaluator = a1.TYPES, a1.PAIRS, a1.Evaluator


def mk_k(k, *parts):
    d = np.sort(np.hstack(parts), axis=1)[:, :k]
    m = d.mean(axis=1)
    m[~np.isfinite(m)] = np.nan
    return m


def build():
    t0 = time.time()
    d = lib.Data()
    n = len(d.plots)
    T = a1.ft.test_points()
    T = T[T["consensus"].isin(lib.CLS)].reset_index(drop=True)
    Zt, xyt = d.W(T[EMB].to_numpy(np.float32)), T[["x", "y"]].to_numpy()
    Zq, xyq = np.vstack([d.Zp, Zt]), np.vstack([d.xy_p, xyt])
    cls = np.r_[d.cls, T["consensus"].to_numpy()]
    efg = np.r_[d.efg, T["efg"].fillna("NA").to_numpy()]
    top = lambda Z, xy: oc.topk(Zq, xyq, Z, xy, k=KMAX)                    # noqa: E731
    core = d.good["niaps_frac3"].to_numpy() > 1 - 1e-6

    tg, tu = {}, {}                    # good pools by (metric, q) ; unstable pools by (metric, frac)
    for m in METRICS:
        st = -d.good[m].to_numpy()
        ok = np.isfinite(st)
        for q in QG:
            msk = ok & (st >= np.nanquantile(st, 1 - q))
            tg[(m, q)] = top(d.Zg[msk], d.xy_g[msk])
        for u in UF:
            msk = ok & (st <= np.nanquantile(st, u))
            tu[(m, u)] = top(d.Zg[msk], d.xy_g[msk])
        print(f"  stability pools for {m} ({time.time() - t0:.0f}s)", flush=True)
    tg[("all", 1.0)] = top(d.Zg, d.xy_g)
    tg[("all_noncore", 1.0)] = top(d.Zg[~core], d.xy_g[~core])

    nat = d.P[d.P["set"] == "national"]
    Zs = lambda df: (d.W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy())  # noqa: E731
    crop = d.bad["cultivated_test"].to_numpy().astype(bool)
    R, D, ids, tf = oc.core_grid()
    adj = oc.adjacency(R, ids)
    N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    N["core_km"] = oc.core_km(N, R, D, ids, tf)
    oth = N[(N["role"] == "good") & (N["bioregion_id"] != 20)].reset_index(drop=True)
    Zo, xyo = Zs(oth)
    sel, _ = oc.select_other(20, d.Zg, oth, Zo, adj, np.random.default_rng(SEED))
    Nn = N.merge(pd.read_parquet(lib.HERE / "data" / "niaps_national.parquet")[["pid", "niaps_frac3"]], on="pid")
    Nc = Nn[Nn["niaps_frac3"] > 1 - 1e-6]
    Pb = nat[nat["niaps_frac3"] > 1 - 1e-6]
    Cc = pd.concat([Nc[["pid"] + EMB + ["x", "y"]], Pb[["pid"] + EMB + ["x", "y"]]]).drop_duplicates("pid")
    bads = {"conv": (d.Zb, d.xy_b), "crop": (d.Zb[crop], d.xy_b[crop]), "built": (d.Zb[~crop], d.xy_b[~crop]),
            "niaps_core": Zs(Cc), "abandoned": Zs(nat[nat["role"] == "unlabelled"]),
            "oth_any": (Zo[sel["D0_all"]], xyo[sel["D0_all"]]), "oth_10": (Zo[sel["D10_all"]], xyo[sel["D10_all"]]),
            "oth_adj10": (Zo[sel["D10_adj"]], xyo[sel["D10_adj"]])}
    tb = {k: top(*v) for k, v in bads.items()}
    print(f"pools ready ({time.time() - t0:.0f}s)", flush=True)
    return d, n, cls, efg, xyq, tg, tu, tb


def candidates(rng):
    out = [{"name": "F1", "metric": "all", "q": 1.0, "u": 0.0, "k": 25, "bad": ["conv"], "mode": "pooled", "w": {}},
           {"name": "F2", "metric": "iav", "q": 0.25, "u": 0.10, "k": 25, "bad": ["conv"], "mode": "pooled", "w": {}}]
    oth_opts = [None, "oth_any", "oth_10", "oth_adj10"]
    seen = set()
    while len(out) < N_CAND + 2:
        metric = str(rng.choice(["all", "all_noncore"] + METRICS, p=[0.05, 0.05] + [0.9 / 6] * 6))
        q = 1.0 if metric.startswith("all") else float(rng.choice(QG))
        u = 0.0 if metric.startswith("all") else float(rng.choice([0.0] + UF))
        bad = ["conv"]
        if rng.random() < 0.3:
            bad.append("niaps_core")
        if rng.random() < 0.3:
            bad.append("abandoned")
        o = oth_opts[int(rng.integers(0, 4))]
        if o:
            bad.append(o)
        if rng.random() < 0.2:
            bad += ["crop", "built"]
        mode = str(rng.choice(["pooled", "wmean"], p=[0.55, 0.45]))
        w = {c: float(rng.choice([0.25, 0.5, 1.0, 2.0])) for c in bad + (["unst"] if u > 0 else [])} if mode == "wmean" else {}
        k = int(rng.choice(KS))
        key = (metric, q, u, k, tuple(bad), mode, tuple(sorted(w.items())))
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": f"c{len(out)}", "metric": metric, "q": q, "u": u, "k": k, "bad": bad, "mode": mode, "w": w})
    return out


def score(c, tg, tu, tb, cache):
    k = c["k"]
    key = ("g", c["metric"], c["q"], k)
    if key not in cache:
        cache[key] = mk_k(k, tg[(c["metric"], c["q"])])
    mG = cache[key]
    parts = {b: tb[b] for b in c["bad"]}
    if c["u"] > 0:
        parts["unst"] = tu[(c["metric"], c["u"])]
    if c["mode"] == "pooled":
        return dor(mG, mk_k(k, *parts.values()))
    ds, ws = [], []
    for b, t in parts.items():
        kk = ("b", b, c["metric"], c["u"], k) if b == "unst" else ("b", b, k)
        if kk not in cache:
            cache[kk] = mk_k(k, t)
        ds.append(dor(mG, cache[kk]))
        ws.append(c["w"][b])
    ws = np.array(ws)
    return (np.vstack(ds) * ws[:, None]).sum(0) / ws.sum()


def describe(c):
    w = "" if c["mode"] != "wmean" else " w=" + ",".join(f"{a}:{b:g}" for a, b in c["w"].items())
    gd = c["metric"] if c["metric"].startswith("all") else f"{c['metric']} top{int(c['q'] * 100)}%"
    return (f"good={gd} | bad={'+'.join(c['bad'])}" + (f"+unst{int(c['u'] * 100)}%" if c["u"] else "")
            + f" | k={c['k']} {c['mode']}{w}")


def main():
    t0 = time.time()
    d, n, cls, efg, xyq, tg, tu, tb = build()
    cands = candidates(np.random.default_rng(SEED))
    cache = {}
    S = np.full((len(cands), len(cls)), np.nan, np.float32)
    for i, c in enumerate(cands):
        S[i] = score(c, tg, tu, tb, cache)
        if i % 1000 == 0:
            print(f"  scored {i}/{len(cands)} ({time.time() - t0:.0f}s)", flush=True)
    train = np.arange(len(cls)) < n
    ev_tr, ev_te = Evaluator(cls, efg, train), Evaluator(cls, efg, ~train)
    Jtr = np.array([ev_tr.J(S[i]) for i in range(len(cands))])
    Jte = np.array([ev_te.J(S[i]) for i in range(len(cands))])           # recorded only

    fold = d.folds().fold
    nested = []
    for f in np.unique(fold):
        dist, _ = cKDTree(d.xy_p[fold == f]).query(d.xy_p)
        mtr = np.r_[(fold != f) & (dist > lib.EXCL_M), np.zeros(len(cls) - n, bool)]
        mte = np.r_[fold == f, np.zeros(len(cls) - n, bool)]
        e_tr, e_te = Evaluator(cls, efg, mtr), Evaluator(cls, efg, mte)
        b = int(np.nanargmax([e_tr.J(S[i]) for i in range(len(cands))]))
        nested.append({"fold": int(f), "picked": b, "J_held": e_te.J(S[b]), "J_F1_held": e_te.J(S[0]),
                       "J_F2_held": e_te.J(S[1])})
    nd = pd.DataFrame(nested)
    print("\nnested held-out J: picked %.3f | F1 %.3f | F2 %.3f ; paired picked-F2 per fold: %s" % (
        nd.J_held.mean(), nd.J_F1_held.mean(), nd.J_F2_held.mean(),
        np.round(nd.J_held - nd.J_F2_held, 3).tolist()), flush=True)

    order = np.argsort(-Jtr)

    def best_with(pred):
        for i in order:
            if pred(cands[i]):
                return int(i)
    picks = {"best overall": int(order[0]),
             "best with a non-converted bad end": best_with(lambda c: len(c["bad"]) > 1 and c["bad"] != ["conv", "crop", "built"]),
             "best with core NIAPS": best_with(lambda c: "niaps_core" in c["bad"]),
             "best with other-bioregion": best_with(lambda c: any(b.startswith("oth") for b in c["bad"])),
             "best with abandoned": best_with(lambda c: "abandoned" in c["bad"]),
             "best, all-natural good": best_with(lambda c: c["metric"].startswith("all")),
             "best, k=25 pooled": best_with(lambda c: c["k"] == 25 and c["mode"] == "pooled"),
             "F1": 0, "F2": 1}
    rows = []
    for name, i in picks.items():
        tr, te = ev_tr.table(S[i]), ev_te.table(S[i])
        rows.append({"pick": name, "idx": i, "design": describe(cands[i]), "J_train": Jtr[i], "J_test": Jte[i],
                     "train_min_type": min(np.nanmean([tr[(t, p)] for p in PAIRS]) for t in TYPES),
                     "test_min_type": min(np.nanmean([te[(t, p)] for p in PAIRS]) for t in TYPES),
                     **{f"test_{p[0][:3]}_{p[1][:3]}": float(np.nanmean([te[(t, p)] for t in TYPES])) for p in PAIRS}})
    pk = pd.DataFrame(rows)
    pd.set_option("display.width", 280, "display.max_colwidth", 100)
    print(pk.round(3).to_string(index=False), flush=True)

    te_idx = np.flatnonzero(~train)
    boot = {}
    for name in ("best overall", "best with a non-converted bad end", "best with core NIAPS", "best, k=25 pooled"):
        for base in ("F1", "F2"):
            boot[f"{name} - {base}"] = a1.paired_boot(cls[te_idx], efg[te_idx], xyq[te_idx],
                                                      S[picks[name]][te_idx], S[picks[base]][te_idx])
            print(f"{name} - {base}: " + "  ".join(
                f"{g} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]" for g, r in boot[f'{name} - {base}'].items()),
                flush=True)
    pt = {}
    for name in ("best overall", "best with core NIAPS", "F1", "F2"):
        i = picks[name]
        te = ev_te.table(S[i])
        pt[name] = {f"{t}|{p[0]}-{p[1]}": te[(t, p)] for t in TYPES for p in PAIRS}
    cdf = pd.DataFrame({"design": [describe(c) for c in cands], "metric": [c["metric"] for c in cands],
                        "q": [c["q"] for c in cands], "u": [c["u"] for c in cands], "k": [c["k"] for c in cands],
                        "bad": ["+".join(c["bad"]) for c in cands], "mode": [c["mode"] for c in cands],
                        "J_train": Jtr, "J_test": Jte})
    cdf.to_parquet(OUT / "autoresearch2_candidates.parquet", index=False)
    print("\nrank corr J_train vs J_test:", round(float(spearmanr(Jtr, Jte, nan_policy="omit").statistic), 3))
    print("top 40 by J_train: mean J_train %.3f -> mean J_test %.3f" % (np.mean(np.sort(Jtr)[-40:]), Jte[order[:40]].mean()))
    # what each knob does, averaged over designs (train J)
    for col in ("metric", "q", "u", "k", "mode"):
        print(f"\nmean J_train / J_test by {col}:")
        print(cdf.groupby(col)[["J_train", "J_test"]].mean().round(3).to_string())
    (OUT / "autoresearch2.json").write_text(json.dumps({"nested": nested, "picks": rows, "per_type_test": pt,
                                                        "paired_bootstrap_test": boot}, indent=1, default=float))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
