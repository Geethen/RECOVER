"""The deployed v8 score as a 3-class thicket condition map, assessed with SBAPP's design-based
(Olofsson / Stehman stratified) estimator on the independent expert reference sample -- the same
design, scenario, strata and transformed mask as 10_olofsson_rf_vs_dor.py, which supplies the RF map
and all the plumbing; only the map class changes.

v8 map class: the transformed mask from the RF land-cover mask (-1), as for RF and DoR in script 10;
elsewhere the deployed v8 score (v8/deploy.py, Albany Thicket model, embeddings of the assessment
year for probes and pools) cut into intact / moderate / severe with two cut points per EFG fitted on
the 2,353 SBAPP training plots (balanced accuracy, 10_olofsson_rf_vs_dor.fit_cuts). v8 itself uses no
condition labels, so the training plots only place the cuts; the reference sample is not used.
Years 2025 (SBAPP's publication year) and 2022. Paired OA difference RF - v8 with its stratified SE.

Output: national/data/aef/thicket/olofsson_v8.json, v8/figures/olofsson_v8_<year>.png
Run: pixi run python national/16_olofsson_v8.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("o10", HERE / "10_olofsson_rf_vs_dor.py")
o10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o10)
sys.path.insert(0, str(HERE.parent / "v8"))
import deploy                                    # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402

SDIR, CLS, CODE, MODE, EMB = o10.SDIR, o10.CLS, o10.CODE, o10.MODE, o10.EMB
INV = {v: k for k, v in CODE.items()}
ORDER = ["intact", "moderate", "severe", "transformed"]


def paired_oa_diff(m, sp, pts, merged, areas_fill, a, b, both):
    """Stratified estimate of OA(a) - OA(b) on the same points (script 10's construction)."""
    cd, n = defaultdict(lambda: defaultdict(int)), {}
    for i, pid in enumerate(sp["id"]):
        if not both[i]:
            continue
        g = pts[int(pid)]["stratum"]
        if g not in areas_fill:
            continue
        ref = m.remap_label(merged[int(pid)]["label"], MODE)
        if ref is None:
            continue
        cd[g][(int(INV[a[i]] == ref), int(INV[b[i]] == ref))] += 1
        n[g] = n.get(g, 0) + 1
    cov = {g: A for g, A in areas_fill.items() if n.get(g, 0) > 0}
    est, var = m._terms_w({g: cd[g] for g in cov}, n, cov, lambda c: c[0] - c[1])
    A = sum(cov.values())
    d, se = est / A, math.sqrt(var) / A
    return {"value": d, "se": se, "ci95": [d - 1.96 * se, d + 1.96 * se]}


def plot(out_y, year, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, name in zip(axs, ("rf", "v8")):
        r = out_y[name]
        M = np.array([[r["error_matrix_pct"].get(i, {}).get(j, 0.0) for j in ORDER] for i in ORDER])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=max(25, M.max()))
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                        color="white" if M[i, j] > 15 else "#0b0b0b", fontsize=9)
        ua, pa = r["users_accuracy"], r["producers_accuracy"]
        ax.set_yticks(range(4), [f"{c}\nUA {ua[c]['value']:.2f} [{ua[c]['ci95'][0]:.2f}, {ua[c]['ci95'][1]:.2f}]"
                                 if c in ua else c for c in ORDER], fontsize=8)
        ax.set_xticks(range(4), [f"{c}\nPA {pa[c]['value']:.2f}\n[{pa[c]['ci95'][0]:.2f}, {pa[c]['ci95'][1]:.2f}]"
                                 if c in pa else c for c in ORDER], fontsize=8)
        ax.set_ylabel("map class")
        ax.set_xlabel("reference class (expert)")
        oa = r["overall_accuracy"]
        ax.set_title(f"{'RF (SBAPP)' if name == 'rf' else 'v8 deployed score'}: OA {oa['value']:.3f} "
                     f"[{oa['ci95'][0]:.3f}, {oa['ci95'][1]:.3f}]", loc="left", fontsize=10)
    d = out_y["oa_difference_rf_minus_v8"]
    fig.suptitle(f"{year}: estimated area proportions (% of thicket area), Olofsson/Stehman stratified estimator; "
                 f"OA(RF) - OA(v8) = {d['value']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    m = o10._load(o10.SBAPP / "analysis" / "30_area_estimation_round2.py", "sbapp_area_round2")
    pts = m.load_points()
    design = json.loads(m.DESIGN_JSON.read_text())
    areas = {k: float(v) for k, v in design["area_ha"].items()}
    r1, _, _ = m.load_round1_base()
    r2, _ = m.load_round2_rows()
    merged, *_ = m.merge_reference_set(r1, r2)
    empty = "AT15_transformed"
    pool = {g: A for g, A in areas.items() if g.endswith("_transformed") and g != empty}
    eps = areas[empty] / sum(pool.values())
    areas_fill = {g: (A * (1 + eps) if g in pool else A) for g, A in areas.items() if g != empty}

    sp = pd.read_csv(m.POINTS_CSV, encoding="utf-8-sig")
    sp = sp[sp["id"].isin(merged.keys())].reset_index(drop=True)
    meta = pd.read_parquet(SDIR / "meta.parquet")
    ex = meta[meta["kind"] == "expert"]
    pid_of = dict(zip(o10.key(ex["lon"].to_numpy(), ex["lat"].to_numpy()), ex["pid"]))
    sp["pid"] = [pid_of.get(k) for k in o10.key(sp["lon"].to_numpy(), sp["lat"].to_numpy())]
    xy_of = meta.drop_duplicates("pid").set_index("pid")[["x", "y"]]
    trn = pd.read_csv(SDIR / "expert_points_scored.csv")
    trn = trn[trn["train_class"].isin(CLS)].merge(meta[["pid", "x", "y"]], on="pid")
    trn["efg"] = trn["efg"].fillna(trn["EFG"])

    res = {"design": "SBAPP 30_area_estimation_round2, scenario B, AT15_transformed filled; map = deployed v8 "
                     "(Albany Thicket model) with per-EFG cuts fitted on the SBAPP training plots",
           "n_reference": len(sp), "years": {}}
    for year in (2025, 2022):
        lon, lat = sp["lon"].to_numpy(), sp["lat"].to_numpy()
        rf = o10.rf_class(year, lon, lat)
        N = deploy.national(year)
        model = deploy.build(N, 20, year)
        E = o10.load_emb(year, set(trn["pid"]) | set(sp["pid"].dropna()))
        Xt = E.reindex(trn["pid"])[EMB].to_numpy(np.float32)
        okt = np.isfinite(Xt).all(1)
        st = np.full(len(trn), np.nan, np.float32)
        st[okt] = deploy.score(model, Xt[okt], trn[["x", "y"]].to_numpy()[okt])
        has = sp["pid"].notna().to_numpy()
        Xs = E.reindex(sp.loc[has, "pid"])[EMB].to_numpy(np.float32)
        oks = np.isfinite(Xs).all(1)
        idx = np.flatnonzero(has)[oks]
        ss = np.full(len(sp), np.nan, np.float32)
        ss[idx] = deploy.score(model, Xs[oks], xy_of.loc[sp["pid"].to_numpy()[idx]].to_numpy())
        v8 = np.full(len(sp), -99, int)
        v8[rf == -1] = -1
        y = trn["train_class"].to_numpy()
        cuts_by = {}
        for efg in sorted(trn["efg"].dropna().unique()):
            te = (trn["efg"] == efg).to_numpy() & np.isfinite(st)
            cuts_by[efg] = o10.fit_cuts(st[te], y[te])
            se = (sp["efg"] == efg).to_numpy() & np.isfinite(ss) & (rf != -1)
            v8[se] = o10.classify(ss[se], cuts_by[efg])
        both = (v8 != -99) & (rf != -99)
        out_y = {"cuts_by_efg": cuts_by, "n_both": int(both.sum()), "model": model.info}
        for name, cls in (("rf", rf), ("v8", v8)):
            P = {}
            for i, pid in enumerate(sp["id"]):
                if both[i]:
                    p = dict(pts[int(pid)])
                    p["cls2025"] = int(cls[i])          # the estimator reads the map class here
                    P[int(pid)] = p
            rows = {k: v for k, v in merged.items() if k in P}
            out_y[name] = o10.summarise(m.run_scenario(rows, P, areas_fill, MODE))
        out_y["oa_difference_rf_minus_v8"] = paired_oa_diff(m, sp, pts, merged, areas_fill, rf, v8, both)
        res["years"][str(year)] = out_y
        oa = lambda k: out_y[k]["overall_accuracy"]        # noqa: E731
        print(f"{year}: n={both.sum()}  OA RF {oa('rf')['value']:.3f} {np.round(oa('rf')['ci95'], 3)}  "
              f"v8 {oa('v8')['value']:.3f} {np.round(oa('v8')['ci95'], 3)}  "
              f"RF-v8 {out_y['oa_difference_rf_minus_v8']['value']:+.3f} "
              f"{np.round(out_y['oa_difference_rf_minus_v8']['ci95'], 3)}", flush=True)
        plot(out_y, year, HERE.parent / "v8" / "figures" / f"olofsson_v8_{year}.png")
    (SDIR / "olofsson_v8.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
