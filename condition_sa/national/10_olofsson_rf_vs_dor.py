"""RF probability rasters vs DoR, assessed with SBAPP's design-based (Olofsson)
accuracy estimator on the independent expert reference sample.

Reference sample, design and estimator are SBAPP's own, imported unchanged from
SBAPP_Stephni/analysis/30_area_estimation_round2.py (Olofsson et al. 2014 /
Stehman 2014 general stratified estimator; strata = vegetation type x 2022
4-class map, 72 strata) with the publication settings of 35_publication_area_
tables.py: scenario B (nothicket -> severe) and the empty AT15_transformed
stratum filled as in 34_*.py. Only the MAP class at each sample point changes:

  * RF  : argmax(p_intact, p_moderate, p_severe) read from the RF probability
          rasters (RF_prob*_solid_thicket_<year>-*.tif); -1 = transformed (the
          land-cover mask), exactly as SBAPP's ClassGrid does.
  * DoR : same transformed mask. Elsewhere DoR = m_bad / (m_good + m_bad) with
          good refs = intact training plots, bad refs = severe training plots of
          the point's EFG, same year (k = 25, whitened per EFG and year). Two cut
          points turn it into intact / moderate / severe; they are fitted per EFG
          on the training plots' out-of-fold DoR (10 knndm folds, as 08_rf_vs_dor),
          maximising balanced accuracy -- the same training plots, and the same
          three labels, the RF was trained on.

Assessment year 2025 (as SBAPP publishes); 2022 as a check. Also: the paired
difference in overall accuracy (RF - DoR) with its stratified SE.

Output: national/data/aef/thicket/olofsson_rf_vs_dor.json
"""
from __future__ import annotations

import glob
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline" / "src"))
from condition.folds import knndm_folds                         # noqa: E402
from condition.whiten import fit_whitener                       # noqa: E402

SDIR = HERE / "data" / "aef" / "thicket"
SBAPP = HERE.parents[3] / "SBAPP_Stephni"
EMB = [f"A{i:02d}" for i in range(64)]
K = 25
CLS = ["intact", "moderate", "severe"]
CODE = {"intact": 0, "moderate": 1, "severe": 2, "transformed": -1}
MODE = "severe"                         # SBAPP publication scenario B


def _load(path, name):
    # SBAPP's script 14 (pulled in through 30 -> 23 -> 22) imports ppi_py at module
    # level for its prediction-powered estimates; nothing used here calls it.
    if "ppi_py" not in sys.modules:
        import types
        stub = types.ModuleType("ppi_py")
        stub.ppi_mean_ci = stub.ppi_mean_pointestimate = None
        sys.modules["ppi_py"] = stub
    if str(path.parent) not in sys.path:
        sys.path.append(str(path.parent))       # SBAPP's own helper modules
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def key(lon, lat):
    return pd.Series(np.round(lon, 5)).astype(str).values + "," + pd.Series(np.round(lat, 5)).astype(str).values


def rf_class(year: int, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """SBAPP ClassGrid logic: argmax of the 3 bands, -1 where band 1 <= -0.5."""
    pat = "RF_probability_surfaces_solid_thicket_2022-*.tif" if year == 2022 else \
        "RF_prob_surfaces_solid_thicket_2025-*.tif"
    out = np.full(len(lon), -99, dtype=int)
    xy = np.c_[lon, lat]
    for f in sorted(SBAPP.glob(pat)):
        with rasterio.open(f) as s:
            b = s.bounds
            sel = np.where((lon >= b.left) & (lon <= b.right) & (lat >= b.bottom)
                           & (lat <= b.top) & (out == -99))[0]
            if not len(sel):
                continue
            v = np.array(list(s.sample(xy[sel], indexes=[1, 2, 3])), dtype=np.float32)
            ok = np.all(np.isfinite(v), axis=1) & (v[:, 0] != -9999)
            tr = ok & (v[:, 0] <= -0.5)
            res = np.full(len(sel), -99, dtype=int)
            res[tr] = -1
            nat = ok & ~tr
            res[nat] = np.argmax(v[nat], axis=1)
            out[sel] = res
    return out


def load_emb(year: int, pids: set) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(SDIR / f"{year}_*.parquet"))):
        d = pd.read_parquet(f, columns=["point_id"] + EMB)
        parts.append(d[d["point_id"].isin(pids)])
    return pd.concat(parts).drop_duplicates("point_id").set_index("point_id")


def topk(Zq, Zr):
    s = Zq @ Zr.T
    top = -np.partition(-s, K - 1, axis=1)[:, :K]
    return (1.0 - top).mean(axis=1)


def dor(Zq, Zg, Zb):
    mg, mb = topk(Zq, Zg), topk(Zq, Zb)
    return mb / (mg + mb + 1e-12)


def fit_cuts(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Cut points (lo < hi): severe < lo <= moderate < hi <= intact, maximising
    balanced accuracy over the three classes."""
    qs = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 97)))
    best, cuts = -1.0, (qs[0], qs[-1])
    for i, lo in enumerate(qs):
        for hi in qs[i:]:
            pred = np.where(score >= hi, "intact", np.where(score >= lo, "moderate", "severe"))
            ba = np.mean([(pred[y == c] == c).mean() for c in CLS])
            if ba > best:
                best, cuts = ba, (float(lo), float(hi))
    return cuts


def classify(score, cuts):
    lo, hi = cuts
    return np.where(score >= hi, 0, np.where(score >= lo, 1, 2))


def summarise(sc: dict) -> dict:
    Z = 1.959963984540054
    ci = lambda r: [max(0.0, r["value"] - Z * r["se"]), min(1.0, r["value"] + Z * r["se"])]
    out = {"overall_accuracy": {**sc["overall_accuracy"], "ci95": ci(sc["overall_accuracy"])}}
    for k in ("users_accuracy", "producers_accuracy", "f1"):
        out[k] = {c: {"value": r["value"], "se": r["se"], "ci95": ci(r)} for c, r in sc[k].items()}
    tot = sc["area_total_ha"]
    out["error_matrix_pct"] = {i: {j: 100 * v / tot for j, v in row.items()}
                               for i, row in sc["error_matrix_area_ha"].items()}
    out["map_class_area_ha"] = {c: r["area_ha"] for c, r in sc["map_class_area"].items()}
    out["reference_area_ha"] = {c: {"area_ha": r["area_ha"], "ci95_ha": r["ci95_ha"]}
                                for c, r in sc["reference_area"].items()}
    out["n_used"] = sc["n_used"]
    return out


def main():
    m = _load(SBAPP / "analysis" / "30_area_estimation_round2.py", "sbapp_area_round2")
    pts = m.load_points()
    design = json.loads(m.DESIGN_JSON.read_text())
    areas = {k: float(v) for k, v in design["area_ha"].items()}
    r1, _, _ = m.load_round1_base()
    r2, _ = m.load_round2_rows()
    merged, *_ = m.merge_reference_set(r1, r2)
    # AT15_transformed fill, as 34_/35_
    empty = "AT15_transformed"
    pool = {g: A for g, A in areas.items() if g.endswith("_transformed") and g != empty}
    eps = areas[empty] / sum(pool.values())
    areas_fill = {g: (A * (1 + eps) if g in pool else A) for g, A in areas.items() if g != empty}

    sp = pd.read_csv(m.POINTS_CSV, encoding="utf-8-sig")
    sp = sp[sp["id"].isin(merged.keys())].reset_index(drop=True)
    meta = pd.read_parquet(SDIR / "meta.parquet")
    ex = meta[meta["kind"] == "expert"]
    pid_of = dict(zip(key(ex["lon"].to_numpy(), ex["lat"].to_numpy()), ex["pid"]))
    sp["pid"] = [pid_of.get(k) for k in key(sp["lon"].to_numpy(), sp["lat"].to_numpy())]
    # Albers x, y of the sample points for knndm (nearest expert point = itself)
    t = cKDTree(ex[["lon", "lat"]].to_numpy())
    _, j = t.query(sp[["lon", "lat"]].to_numpy())
    sp["x"], sp["y"] = ex["x"].to_numpy()[j], ex["y"].to_numpy()[j]
    print(f"reference points {len(sp)}, matched to extracted embeddings {sp['pid'].notna().sum()}")

    trn = pd.read_csv(SDIR / "expert_points_scored.csv")
    trn = trn[trn["train_class"].isin(CLS)].merge(meta[["pid", "x", "y"]], on="pid")
    trn["efg"] = trn["efg"].fillna(trn["EFG"])
    fr = knndm_folds(trn[["x", "y"]].to_numpy(), sp[["x", "y"]].to_numpy(), seed=42)
    trn["fold"] = fr.fold

    res = {"design": "SBAPP 30_area_estimation_round2 (Olofsson/Stehman stratified), scenario B, "
                     "AT15_transformed filled (34_/35_)",
           "n_reference": len(sp), "knndm": fr.summary(), "years": {}}
    for year in (2025, 2022):
        lon, lat = sp["lon"].to_numpy(), sp["lat"].to_numpy()
        rf = rf_class(year, lon, lat)
        stored = sp[f"cls{year}"].to_numpy()
        print(year, "RF raster class == stored cls:", float((rf == stored).mean()))
        E = load_emb(year, set(trn["pid"]) | set(sp["pid"].dropna()))
        dcls = np.full(len(sp), -99, dtype=int)
        dcls[rf == -1] = -1
        dor_val = np.full(len(sp), np.nan)
        cuts_by = {}
        Xt = E.reindex(trn["pid"])[EMB].to_numpy(np.float32)
        okt = np.isfinite(Xt).all(axis=1)
        for efg in sorted(trn["efg"].dropna().unique()):
            te = (trn["efg"] == efg).to_numpy() & okt
            se = (sp["efg"] == efg).to_numpy() & sp["pid"].notna().to_numpy()
            Xs = E.reindex(sp.loc[se, "pid"])[EMB].to_numpy(np.float32)
            oks = np.isfinite(Xs).all(axis=1)
            W = fit_whitener(np.vstack([Xt[te], Xs[oks]]), seed=123)
            Zt = W(np.nan_to_num(Xt))
            y = trn["train_class"].to_numpy()
            oof = np.full(len(trn), np.nan)
            for f in range(fr.k):
                q = te & (trn["fold"].to_numpy() == f)
                fit = te & (trn["fold"].to_numpy() != f)
                if q.any():
                    oof[q] = dor(Zt[q], Zt[fit & (y == "intact")], Zt[fit & (y == "severe")])
            cuts = fit_cuts(oof[te], y[te])
            cuts_by[efg] = cuts
            idx = np.flatnonzero(se)[oks]
            d = dor(W(Xs[oks]), Zt[te & (y == "intact")], Zt[te & (y == "severe")])
            dor_val[idx] = d
            nt = rf[idx] != -1
            dcls[idx[nt]] = classify(d[nt], cuts)
        miss = (dcls == -99) & (rf != -99)
        print(year, "points with no DoR class (no embedding):", int(miss.sum()))
        # evaluate both maps on the same points: those both can classify
        both = (dcls != -99) & (rf != -99)
        out_y = {"cuts_by_efg": cuts_by, "n_both": int(both.sum()),
                 "rf_matches_stored_cls": float((rf == stored).mean())}
        for name, cls in (("rf", rf), ("dor", dcls)):
            P = {}
            for i, pid in enumerate(sp["id"]):
                if not both[i]:
                    continue
                p = dict(pts[int(pid)])
                p["cls2025"] = int(cls[i])          # the estimator reads the map class here
                P[int(pid)] = p
            rows = {k: v for k, v in merged.items() if k in P}
            sc = m.run_scenario(rows, P, areas_fill, MODE)
            out_y[name] = summarise(sc)
        # paired OA difference: per point w = 1[RF right] - 1[DoR right]
        counts = {}
        n = {}
        for i, pid in enumerate(sp["id"]):
            if not both[i]:
                continue
            p = pts[int(pid)]
            g = p["stratum"]
            if g not in areas_fill:
                continue
            ref = m.remap_label(merged[int(pid)]["label"], MODE)
            if ref is None:
                continue
            inv = {v: k for k, v in CODE.items()}
            cell = (int(inv[rf[i]] == ref), int(inv[dcls[i]] == ref))
            counts.setdefault(g, {}).setdefault(cell, 0)
            counts[g][cell] += 1
            n[g] = n.get(g, 0) + 1
        cov = {g: A for g, A in areas_fill.items() if n.get(g, 0) > 0}
        cnt = {g: counts.get(g, {}) for g in cov}
        from collections import defaultdict
        cd = defaultdict(lambda: defaultdict(int))
        for g, c in cnt.items():
            for cell, v in c.items():
                cd[g][cell] = v
        est, var = m._terms_w(cd, n, cov, lambda cell: cell[0] - cell[1])
        A = sum(cov.values())
        dlt, se = est / A, math.sqrt(var) / A
        out_y["oa_difference_rf_minus_dor"] = {"value": dlt, "se": se,
                                               "ci95": [dlt - 1.96 * se, dlt + 1.96 * se]}
        res["years"][str(year)] = out_y
        oa = lambda k: out_y[k]["overall_accuracy"]
        print(f"{year}: n={both.sum()}  OA RF {oa('rf')['value']:.3f} {np.round(oa('rf')['ci95'],3)}"
              f"  DoR {oa('dor')['value']:.3f} {np.round(oa('dor')['ci95'],3)}  "
              f"diff {dlt:+.3f} +/- {1.96*se:.3f}")
        for k in ("users_accuracy", "producers_accuracy", "f1"):
            print("  ", k, {c: (round(out_y['rf'][k][c]['value'], 3), round(out_y['dor'][k][c]['value'], 3))
                            for c in out_y['rf'][k]})
    (SDIR / "olofsson_rf_vs_dor.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
