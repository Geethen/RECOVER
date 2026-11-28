"""v8 experiment 20: search for a label-free reference design that ranks thicket condition
better than the current DoR while every ingredient is an ecologically defensible end of the axis.

Protocol (fixed before the first run; nothing is tuned on the expert test points)
  design space   good pool x bad end-members x aggregation, 4,000 random designs + the
                 two named baselines (F1 all natural vs converted, F2 stable quarter vs
                 converted + 10% most variable naturals).
                   good     all natural; non-core-NIAPS; stable quarter / half (least
                            inter-annual change); stable quarter without core NIAPS;
                            naturals minus the 10% most variable
                   bad      converted land is ALWAYS present (transformation end-member);
                            optional: cropland / built-up separately, the 10% / 20% most
                            variable naturals, core NIAPS (invaded), abandoned land,
                            other-bioregion naturals (any depth / >= 10 km / adjacent)
                   mode     pooled (one bad pool), wmean (weighted mean of the end-member
                            DoRs), min (the worst end-member)
  objective      J = mean of the three class-pair AUCs (intact/severe, intact/moderate,
                 moderate/severe) averaged over the three thicket types -- moderate and
                 every type count, not only the easy intact-vs-severe pair
  selection bias nested: for each of the 10 geographic knndm folds the design is picked on
                 the other folds (plots within 3 km of the fold dropped) and scored on the
                 held-out fold. The final pick (all training plots) is then scored ONCE on
                 the expert-consensus test points (640 / 493 / 699), paired cell-bootstrap
                 against F1 and F2.
Output: v8/results/autoresearch.json, autoresearch_candidates.parquet
Run:    pixi run python v8/20_autoresearch.py
"""
from __future__ import annotations

import importlib.util
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

import lib
from lib import EMB, ORD

OUT = lib.HERE / "results"
N_CAND, SEED, N_BOOT, CELL_M = 4000, 7, 1000, 5_000.0
PAIRS = [("intact", "severe"), ("intact", "moderate"), ("moderate", "severe")]
TYPES = ["AridThicket", "MesicThicket", "ValleyThicket"]


def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


oc, ft = load("12_other_cores.py", "oc"), load("11_frozen_test.py", "ft")
mk, dor = oc.mk, oc.dor


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


class Evaluator:
    """AUC pairs per type for a score vector over a probe set with labels (cls, efg)."""

    def __init__(self, cls, efg, mask=None):
        self.cls, self.efg = cls, efg
        self.mask = np.ones(len(cls), bool) if mask is None else mask
        self.idx = {(t, p): (np.flatnonzero(self.mask & (efg == t) & (cls == p[0])),
                             np.flatnonzero(self.mask & (efg == t) & (cls == p[1])))
                    for t in TYPES for p in PAIRS}

    def table(self, s):
        return {(t, p): auc(s[a], s[b]) for (t, p), (a, b) in self.idx.items()}

    def J(self, s):
        return float(np.nanmean(list(self.table(s).values())))


def build():
    t0 = time.time()
    d = lib.Data()
    n = len(d.plots)
    T = ft.test_points()
    T = T[T["consensus"].isin(lib.CLS)].reset_index(drop=True)
    Zt, xyt = d.W(T[EMB].to_numpy(np.float32)), T[["x", "y"]].to_numpy()
    Zq, xyq = np.vstack([d.Zp, Zt]), np.vstack([d.xy_p, xyt])
    cls = np.r_[d.cls, T["consensus"].to_numpy()]
    efg = np.r_[d.efg, T["efg"].fillna("NA").to_numpy()]
    nt = len(Zq) - n
    print(f"probes {n} plots + {nt} test ({time.time() - t0:.0f}s)", flush=True)

    st = -d.good["iav"].to_numpy()
    core = d.good["niaps_frac3"].to_numpy() > 1 - 1e-6
    hi25, hi50 = st >= np.nanquantile(st, 0.75), st >= np.nanquantile(st, 0.50)
    lo10, lo20 = st <= np.nanquantile(st, 0.10), st <= np.nanquantile(st, 0.20)
    goods = {"all": np.ones(len(d.Zg), bool), "noncore": ~core, "stable25": hi25 & ~lo10,
             "stable50": hi50, "stable25_noncore": hi25 & ~lo10 & ~core, "minus_unst10": ~lo10}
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
    Ab = nat[nat["role"] == "unlabelled"]

    bads = {  # name -> (Z, xy)
        "conv": (d.Zb, d.xy_b), "crop": (d.Zb[crop], d.xy_b[crop]), "built": (d.Zb[~crop], d.xy_b[~crop]),
        "unst10": (d.Zg[lo10], d.xy_g[lo10]), "unst20": (d.Zg[lo20], d.xy_g[lo20]),
        "niaps_core": Zs(Cc), "abandoned": Zs(Ab),
        "oth_any": (Zo[sel["D0_all"]], xyo[sel["D0_all"]]), "oth_10": (Zo[sel["D10_all"]], xyo[sel["D10_all"]]),
        "oth_adj10": (Zo[sel["D10_adj"]], xyo[sel["D10_adj"]]),
    }
    tg = {k: oc.topk(Zq, xyq, d.Zg[m], d.xy_g[m]) for k, m in goods.items()}
    tb = {k: oc.topk(Zq, xyq, Z, xy) for k, (Z, xy) in bads.items()}
    print("sizes good:", {k: int(m.sum()) for k, m in goods.items()}, flush=True)
    print("sizes bad:", {k: len(v[0]) for k, v in bads.items()}, f"({time.time() - t0:.0f}s)", flush=True)
    return d, n, cls, efg, xyq, tg, tb, T


def score(cfg, tg, tb, mg_cache, mb_cache):
    g, comps, mode, w = cfg["good"], cfg["bad"], cfg["mode"], cfg["w"]
    mG = mg_cache[g]
    if mode == "pooled":
        return dor(mG, mk(*[tb[c] for c in comps]))
    ds = [dor(mG, mb_cache[c]) for c in comps]
    if mode == "min":
        return np.nanmin(np.vstack(ds), axis=0)
    ww = np.array([w[c] for c in comps], float)
    return (np.vstack(ds) * ww[:, None]).sum(0) / ww.sum()


def candidates(rng):
    goods = ["all", "noncore", "stable25", "stable50", "stable25_noncore", "minus_unst10"]
    opt = ["crop", "built", "unst10", "unst20", "niaps_core", "abandoned", "oth_any", "oth_10", "oth_adj10"]
    out = [{"name": "F1 all vs conv", "good": "all", "bad": ["conv"], "mode": "pooled", "w": {}},
           {"name": "F2 stable25 vs conv+unst10", "good": "stable25", "bad": ["conv", "unst10"],
            "mode": "pooled", "w": {}}]
    seen = set()
    while len(out) < N_CAND + 2:
        extra = [c for c in opt if rng.random() < 0.3]
        if ("crop" in extra or "built" in extra) and "unst20" in extra:
            pass
        if "unst10" in extra and "unst20" in extra:
            extra.remove("unst20")
        if sum(c.startswith("oth") for c in extra) > 1:
            keep = [c for c in extra if c.startswith("oth")][0]
            extra = [c for c in extra if not c.startswith("oth") or c == keep]
        bad = ["conv"] + extra
        mode = rng.choice(["pooled", "wmean", "min"], p=[0.5, 0.35, 0.15])
        w = {c: float(rng.choice([0.25, 0.5, 1.0, 2.0])) for c in bad}
        if mode != "wmean":
            w = {}
        key = (rng.choice(goods), tuple(bad), mode, tuple(sorted(w.items())))
        g = key[0]
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": f"c{len(out)}", "good": str(g), "bad": bad, "mode": str(mode), "w": w})
    return out


def describe(c):
    w = ("" if c["mode"] != "wmean" else " w=" + ",".join(f"{k}:{v:g}" for k, v in c["w"].items()))
    return f"good={c['good']} | bad={'+'.join(c['bad'])} | {c['mode']}{w}"


def paired_boot(cls, efg, xy, sa, sb, groups=("all",) + tuple(TYPES), seed=SEED):
    """Cell-bootstrap CI for J(sa) - J(sb) on a probe set, overall and per type."""
    cells = (np.floor(xy[:, 0] / CELL_M).astype(np.int64) * 100_000 + np.floor(xy[:, 1] / CELL_M).astype(np.int64))
    u, inv = np.unique(cells, return_inverse=True)
    by = [np.flatnonzero(inv == i) for i in range(len(u))]
    rng = np.random.default_rng(seed)
    res = {}
    draws = [np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(N_BOOT)]

    def j(s, ii, g):
        e = Evaluator(cls[ii], efg[ii], None if g == "all" else (efg[ii] == g))
        return e.J(s[ii])
    for g in groups:
        full = j(sa, np.arange(len(cls)), g) - j(sb, np.arange(len(cls)), g)
        dd = np.array([j(sa, ii, g) - j(sb, ii, g) for ii in draws])
        res[g] = {"diff": float(full), "ci": [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]}
    return res


def main():
    t0 = time.time()
    d, n, cls, efg, xyq, tg, tb, T = build()
    rng = np.random.default_rng(SEED)
    cands = candidates(rng)
    mg_cache = {k: mk(v) for k, v in tg.items()}
    mb_cache = {k: mk(v) for k, v in tb.items()}
    S = np.full((len(cands), len(cls)), np.nan, np.float32)
    for i, c in enumerate(cands):
        S[i] = score(c, tg, tb, mg_cache, mb_cache)
        if i % 500 == 0:
            print(f"  scored {i}/{len(cands)} ({time.time() - t0:.0f}s)", flush=True)

    train = np.arange(len(cls)) < n
    ev_tr = Evaluator(cls, efg, train)
    ev_te = Evaluator(cls, efg, ~train)
    Jtr = np.array([ev_tr.J(S[i]) for i in range(len(cands))])
    Jte = np.array([ev_te.J(S[i]) for i in range(len(cands))])    # recorded, NOT used for selection

    # ---- nested selection on the training plots
    fold = d.folds().fold
    nested = []
    for f in np.unique(fold):
        dist, _ = cKDTree(d.xy_p[fold == f]).query(d.xy_p)
        trn = (fold != f) & (dist > lib.EXCL_M)
        mtr = np.r_[trn, np.zeros(len(cls) - n, bool)]
        mte = np.r_[fold == f, np.zeros(len(cls) - n, bool)]
        e_tr, e_te = Evaluator(cls, efg, mtr), Evaluator(cls, efg, mte)
        j = np.array([e_tr.J(S[i]) for i in range(len(cands))])
        b = int(np.nanargmax(j))
        nested.append({"fold": int(f), "picked": b, "J_held": e_te.J(S[b]), "J_F1_held": e_te.J(S[0]),
                       "J_F2_held": e_te.J(S[1])})
    nd = pd.DataFrame(nested)
    print("\nnested (held-out fold J): picked %.3f | F1 %.3f | F2 %.3f ; picks: %s" % (
        nd.J_held.mean(), nd.J_F1_held.mean(), nd.J_F2_held.mean(), nd.picked.value_counts().to_dict()), flush=True)

    # ---- named picks on all training plots
    order = np.argsort(-Jtr)
    best = int(order[0])

    def best_with(pred):
        for i in order:
            if pred(cands[i]):
                return int(i)
    picks = {"best overall": best,
             "best with core NIAPS": best_with(lambda c: "niaps_core" in c["bad"]),
             "best with other-bioregion": best_with(lambda c: any(b.startswith("oth") for b in c["bad"])),
             "best with NIAPS + other-bioregion": best_with(lambda c: "niaps_core" in c["bad"] and any(b.startswith("oth") for b in c["bad"])),
             "best with abandoned": best_with(lambda c: "abandoned" in c["bad"]),
             "best without unstable naturals": best_with(lambda c: not any(b.startswith("unst") for b in c["bad"])),
             "best pooled, all-natural good": best_with(lambda c: c["good"] == "all" and c["mode"] == "pooled"),
             "F1": 0, "F2": 1}
    rows = []
    for name, i in picks.items():
        tr, te = ev_tr.table(S[i]), ev_te.table(S[i])
        tr_all = {p: float(np.nanmean([tr[(t, p)] for t in TYPES])) for p in PAIRS}
        te_all = {p: float(np.nanmean([te[(t, p)] for t in TYPES])) for p in PAIRS}
        rows.append({"pick": name, "idx": i, "design": describe(cands[i]), "J_train": Jtr[i], "J_test": Jte[i],
                     **{f"train_{p[0][:3]}_{p[1][:3]}": tr_all[p] for p in PAIRS},
                     **{f"test_{p[0][:3]}_{p[1][:3]}": te_all[p] for p in PAIRS}})
    pk = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(pk.round(3).to_string(index=False), flush=True)

    # ---- per type tables for the picks that matter
    pt = {}
    for name in ("best overall", "best with core NIAPS", "best with NIAPS + other-bioregion", "F1", "F2"):
        i = picks[name]
        tr, te = ev_tr.table(S[i]), ev_te.table(S[i])
        pt[name] = {"train": {f"{t}|{p[0]}-{p[1]}": tr[(t, p)] for t in TYPES for p in PAIRS},
                    "test": {f"{t}|{p[0]}-{p[1]}": te[(t, p)] for t in TYPES for p in PAIRS}}
    # ---- paired bootstrap on the untouched test points (best overall vs F1, F2; best-with-NIAPS vs F1, F2)
    te_idx = np.flatnonzero(~train)
    boot = {}
    for name in ("best overall", "best with core NIAPS", "best with NIAPS + other-bioregion"):
        for base in ("F1", "F2"):
            boot[f"{name} - {base} (test)"] = paired_boot(cls[te_idx], efg[te_idx], xyq[te_idx],
                                                          S[picks[name]][te_idx], S[picks[base]][te_idx])
    for k, v in boot.items():
        print(f"{k}: " + "  ".join(f"{g} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]" for g, r in v.items()), flush=True)

    cdf = pd.DataFrame({"design": [describe(c) for c in cands], "good": [c["good"] for c in cands],
                        "bad": ["+".join(c["bad"]) for c in cands], "mode": [c["mode"] for c in cands],
                        "J_train": Jtr, "J_test": Jte})
    cdf.to_parquet(OUT / "autoresearch_candidates.parquet", index=False)
    print("\nrank correlation J_train vs J_test over all candidates:",
          round(float(spearmanr(Jtr, Jte, nan_policy="omit").statistic), 3))
    print("top 1%% of candidates by J_train: mean J_train %.3f -> mean J_test %.3f" % (
        np.mean(np.sort(Jtr)[-40:]), Jte[np.argsort(-Jtr)[:40]].mean()))
    (OUT / "autoresearch.json").write_text(json.dumps({
        "nested": nested, "picks": rows, "per_type": pt, "paired_bootstrap_test": boot,
        "n_candidates": len(cands)}, indent=1, default=float))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
