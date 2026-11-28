"""The v8 condition score as a reusable scorer: one model per (bioregion, year).

DEPLOYED SETTINGS SINCE 2026-11-12 (user, CONFIG "nested_inv"): invaded points (niaps_frac3 > 0) are never
references (`ref_rule`); nested BO with that rule (v8/bo/nested_driver_inv.py, runs/nested_inv), full-data pick
(k 5, shrink 0.525, cut 0.05, old-field buffer 3 km, mean, adjacent >= 8.25 km) with k then raised to 35: the
narrowest DoR intervals among settings with invaded AUC >= .75 and transformed AUC >= .91 on all data
(v8/bo/top_defensibility.py). Local k = 35 too (user, 2026-11-12: hybrid run with the bioregion settings); the
bioregion scope is the reported (default) scope, the hybrid a sensitivity analysis (REPORT_SCOPE). The nested_final settings (below) are V8_CONFIG=nested_final;
their outputs are in results/archive_nested_final_config.

SETTINGS 2026-11-10 .. 11-12 (user): the nested-CV Bayesian-optimisation pick (v8/bo/nested_driver_final.py;
the pre-stated rule applied to all data, v8/bo/nested_final_pick.py -> v8/bo/runs/nested_final/final_pick.json):
k = 17 (bioregion score), shrink 0.075, stability cut 0.05, old-field buffer 4 km, terms combined by the
arithmetic MEAN (agg_t = 1), adjacent-bioregion naturals >= 1.25 km from a boundary (cap 2,000). The local
(ring) score keeps k_local = 25 (stage-2 optimisation, 2026-11-08). `CONFIG` / V8_CONFIG=oct24 restores the
settings deployed 2026-10-24 .. 2026-11-10 (k 25, shrink 0.2, cut 0.02, old-field 3 km, min, adjacent 10 km);
the description below is of those settings, the structure is unchanged.

FINAL DEPLOYED VERSION (user, 2026-10-17; aggregation changed from mean to min on 2026-10-19, `AGG`):
`score_final` + `calibrate_final`. The raw score is the full v8 DoR -- the minimum (`combine`) of three end-member DoRs against the same stable-natural good pool: converted land
(cropland + built-up), adjacent-bioregion naturals >= 10 km from a boundary, and core NIAPS points (where a
bioregion has >= 25). It is mapped to 0..1 with ClassicHCAS's calibration: a monotone spline (R splinefun
"monoH.FC", hcas_calib.py) through ONE national set of knots per year, x = (0.1st pct, median of highly
modified = cropland + built-up, median of the stable naturals, 99.9th pct) of the national sample's raw v8
scores in the reported bioregions, y = (0, 0.101, 0.944, 1), clipped to [0, 1]. Knots in
results/v8_final_calibration_<year>.json (`fit_final_calibration`). The spline keeps the raw national
ranking and spreads the squeezed raw scale over 0..1.
(`build(..., final=True)` / converted-land-only pools are kept as an option; they are not the final score.)

Same definition as `25_deploy_all_bioregions.py` / V8_SUMMARY.md section 1, without folds (deployment
uses every reference):
  whitener   shrunk (0.2) whitening fitted on the bioregion's natural + abandoned points of that year
  good pool  naturals with `iav` <= 2nd percentile of the bioregion's cropland `iav`, and more than 3 km from
             every old-field pixel (2026-10-24, `far_from_old`; 58_old_field_distance.py); >= 100 needed
  bad end    min (AGG; mean before 2026-10-19) of DoRs against (1) converted land (cropland + built-up), (2) adjacent-bioregion naturals
             >= 10 km from a boundary (cap 2,000; `select_other` "D10_adj"), (3) core NIAPS points of
             the bioregion (`niaps_frac3 == 1`) only if there are >= 25
  score      m = mean cosine distance to the k = 25 nearest references, DoR = m_bad / (m_good + m_bad);
             every reference within 3 km of a probe is excluded from every pool
Embeddings of the scoring year are used for probes AND references (contemporaneous pools); `iav` is
the 2017-2025 stability, the same in every year. The adjacent-pool cap draws from
`default_rng([SEED, bioregion])`, so a bioregion's model does not depend on which others were built.

Speed: probes are scored in chunks with one BLAS product per pool, the 3 km exclusions come from one
`sparse_distance_matrix` call per chunk and pool, and the k-nearest mean is the numba kernel of the
SA pipeline (`condition._kernels.topk_mean_rows`, float64 accumulation, so it agrees with
`12_other_cores.mk` to ~1e-7, not bit for bit; `check()` below measures it).
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import hcas_calib
import lib
from lib import EMB

_s = importlib.util.spec_from_file_location("oc", lib.HERE / "12_other_cores.py")
oc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(oc)
from condition import _kernels                    # noqa: E402
from condition.whiten import fit_whitener, unit_rows   # noqa: E402

CONFIGS = {
    # 2026-11-22 (user): nested_v3 setting ranked 4th on invaded AUC + decisive share (bo/runs/nested_v3, snapped):
    # power mean p = -10 of the sub-scores (close to the minimum), embedding neighbours, pools >= 35 points.
    "v3_k25": dict(k=25, k_local=25, shrink=0.625, cut=0.05, old_km=2.0, agg="pmean-10", adj_km=28.5,
                   no_inv_ref=True, min_pool=35),
    "nested_inv": dict(k=35, k_local=35, shrink=0.525, cut=0.05, old_km=3.0, agg="mean", adj_km=8.25, no_inv_ref=True),
    "nested_final": dict(k=17, k_local=25, shrink=0.075, cut=0.05, old_km=4.0, agg="mean", adj_km=1.25),
    "oct24": dict(k=25, k_local=25, shrink=0.2, cut=0.02, old_km=3.0, agg="min", adj_km=10.0),
}
CONFIG = os.environ.get("V8_CONFIG", "v3_k25")   # nested_inv until 2026-11-22
_C = CONFIGS[CONFIG]
NO_INV_REF = bool(_C.get("no_inv_ref", False)) and os.environ.get("V8_INV_REF") != "1"   # invaded points never refs;
# V8_INV_REF=1: sensitivity run with invaded points allowed as references (41_ tag invref_)
REPORT_SCOPE = os.environ.get("V8_REPORT_SCOPE", "bio")   # reported class scope since 2026-11-12 (user): bio; hyb = sensitivity
# MIN_STABLE: 100 until 2026-10-24, then 25 (user: score bioregions with few references far from old fields)
K, EXCL, CUT, MIN_STABLE, MIN_NIAPS, MIN_WHITEN = int(_C["k"]), lib.EXCL_M, float(_C["cut"]), 25, 25, 500
# 2026-11-12: a pool must hold at least k points (k = 35 > 25), else every pixel's k-NN mean is NaN; with
# MIN_NIAPS 25, bioregions 31 and 67 (28 core invaded points) lost every DoR. The invaded pool, like the adjacent
# pool, is now used only when it holds >= max(25, K) points; the reference pool likewise needs >= max(25, K).
MIN_STABLE, MIN_NIAPS = max(MIN_STABLE, K), max(MIN_NIAPS, K)
# v3_k25: every pool needs >= 35 points (min_pool; the nested_v3 rule), also at k 25.
MIN_STABLE, MIN_NIAPS = max(MIN_STABLE, int(_C.get("min_pool", 0))), max(MIN_NIAPS, int(_C.get("min_pool", 0)))
MIN_ADJ = max(K, int(_C.get("min_pool", 0)))
K_LOCAL, SHRINK, OLD_M, ADJ_KM, ADJ_CAP = int(_C["k_local"]), float(_C["shrink"]), 1000.0 * _C["old_km"], float(_C["adj_km"]), 2000
CHUNK = 2048
# How the per-term DoRs are combined: min 2026-10-19 .. 2026-11-10 (55_aggregation_cv.py), mean before and
# since (nested BO, agg_t = 1). V8_AGG overrides it for comparison runs.
AGG = os.environ.get("V8_AGG", _C["agg"])
NO_OLDRULE = os.environ.get("V8_NO_OLDRULE") == "1"   # reference pool without the 3 km old-field rule
# V8_GRID_FULL=1 (user, 2026-11-15): the 240 m grid points (pid ras_*, 13_raster_candidates.py) took their role from
# SANLC alone; this sensitivity run drops grid "good" points that fail the natural-land criteria 1-3 (SBTN or natural
# forest >= 0.52, gHM <= 0.1, BII >= 0.7; national/22_grid_natural_flags.py) and grid "bad" points that pass them,
# as for the other points (01_build_points.py roles). 41_ tag gridfull_.
GRID_FULL = os.environ.get("V8_GRID_FULL") == "1"
TERMS = ("conv", "adj", "niaps")

# Bioregions left out of reported results for now (25_deploy_all_bioregions.py SKIP; V8_SUMMARY.md s.3).
SKIP = {
    **{b: "gate: too few cropland and/or abandoned points" for b in (5, 17, 18, 32, 33, 38, 65)},
    # 30 and 76 were here ("too few stable naturals") until 2026-11-22: with the 2 km old-field rule of v3_k25 they keep
    # 84 and 48 stable naturals (>= 35) and are reported again (user). V8_CONFIG=nested_inv restores the old list.
    **({30: "too few stable naturals (< 25): no bioregion score", 76: "too few stable naturals (< 25): no bioregion score"}
       if CONFIG != "v3_k25" else {}),
}   # "expected stable naturals < 500" (28, 29, 74) dropped as a reporting rule (user, 2026-10-24)
# Reported with a caveat since 2026-11-06 (user): scored, but the evaluation is unreliable or impossible.
CAVEAT = {
    **{b: "gate: too few abandoned points for the evaluation" for b in (82, 88)},
    **{b: "TWCV effective sample size < 0.3" for b in (11, 86)},
    **({b: "reported since 2026-11-22; not in the nested evaluation (left out when it was run)" for b in (30, 76)}
       if CONFIG == "v3_k25" else {}),
}


@dataclass
class Model:
    bioregion: int
    year: int
    mu: np.ndarray
    W: np.ndarray
    pools: dict = field(default_factory=dict)        # name -> (Z unit rows, xy, cKDTree)
    info: dict = field(default_factory=dict)

    def whiten(self, X):
        return unit_rows((unit_rows(np.asarray(X, np.float32)) - self.mu) @ self.W)


def national(year: int) -> pd.DataFrame:
    """v3 national points with the given year's embedding, NIAPS flags and boundary depth."""
    N = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet",
                        columns=["pid", "role", "bioregion_id", "x", "y", "cultivated_test", "iav"])
    E = pd.read_parquet(lib.HERE / "data" / f"emb_{year}.parquet")
    if GRID_FULL:
        F = pd.read_parquet(lib.HERE.parent / "national" / "data" / "grid_natural_flags.parquet", columns=["pid", "natural"])
        nat = N["pid"].map(F.set_index("pid")["natural"])
        grid = N["pid"].astype(str).str.startswith("ras")
        drop = grid & (((N["role"] == "good") & (nat != 1)) | ((N["role"] == "bad") & (nat == 1)))
        print(f"V8_GRID_FULL: role -> other for {int(drop.sum()):,} grid points "
              f"({int((drop & (N['role'] == 'good')).sum()):,} good, {int((drop & (N['role'] == 'bad')).sum()):,} bad)", flush=True)
        N.loc[drop.to_numpy(), "role"] = "other"     # kept as points (e.g. core invaded pool), never good / bad
    N = N.merge(E, on="pid", how="inner")
    N = N.merge(pd.read_parquet(lib.HERE / "data" / "niaps_national_v3.parquet")[["pid", "niaps_frac3"]],
                on="pid", how="left")
    N["niaps_frac3"] = N["niaps_frac3"].fillna(0.0)
    N = with_old_dist(N)
    R, D, ids, tf = oc.core_grid()
    N["core_km"] = oc.core_km(N, R, D, ids, tf)
    N.attrs["adj"] = oc.adjacency(R, ids)
    return N


def with_old_dist(N: pd.DataFrame, src: str = "old_field_dist_v3.parquet") -> pd.DataFrame:
    """Adds d_old_m, the distance to the nearest old-field pixel (58_old_field_distance.py; inf beyond 10 km)."""
    D = pd.read_parquet(lib.HERE / "data" / src)
    N = N.merge(D, on="pid", how="left")
    if N["d_old_m"].isna().any():
        raise ValueError(f"{int(N['d_old_m'].isna().sum())} points without an old-field distance: rerun 58_")
    return N


def far_from_old(d_old_m) -> np.ndarray:
    """Reference-pool rule (user, 2026-10-24): an untransformed point more than EXCL from every old field.
    V8_NO_OLDRULE=1 switches the rule off (sensitivity run for Discussion 4.2, 2026-10-25)."""
    if NO_OLDRULE:
        return np.ones(np.shape(d_old_m), bool)
    return np.asarray(d_old_m, float) > OLD_M if OLD_M > 0 else np.ones(np.shape(d_old_m), bool)


_INV_PIDS = None


def invaded(pid) -> np.ndarray:
    """True where the sample point has any mapped invasion (niaps_frac3 > 0; niaps_national_v3)."""
    global _INV_PIDS
    if _INV_PIDS is None:
        T = pd.read_parquet(lib.HERE / "data" / "niaps_national_v3.parquet", columns=["pid", "niaps_frac3"])
        _INV_PIDS = T.loc[T["niaps_frac3"].fillna(0.0) > 0, "pid"].to_numpy()
    return np.isin(np.asarray(pid), _INV_PIDS)


def ref_rule(d) -> np.ndarray:
    """Reference rule beyond the stability cut: far from old fields (`far_from_old`) and, under configs with
    no_inv_ref (nested_inv, 2026-11-12), not invaded. `d` needs d_old_m and pid."""
    ok = far_from_old(d["d_old_m"])
    if NO_INV_REF:
        ok = ok & ~invaded(d["pid"])
    return np.asarray(ok, bool)


def build(N: pd.DataFrame, b: int, year: int, oth_u: np.ndarray | None = None, final: bool = False) -> Model | str:
    """The model for bioregion `b`, or a string saying why there is none. `final`: good + converted pools only."""
    df = N[N["bioregion_id"] == b].reset_index(drop=True)
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband, bad = role == "good", role == "unlabelled", role == "bad"
    if good.sum() < 40 or crop.sum() < 40:
        return f"too few naturals ({good.sum()}) or cropland ({crop.sum()}) points"
    if (good | aband).sum() < MIN_WHITEN:
        return f"whitener fit would have {(good | aband).sum()} < {MIN_WHITEN} rows"
    w = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), shrink=SHRINK, seed=lib.SEED)
    m = Model(b, year, w.mu, w.W)
    Z, xy = m.whiten(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy()
    iav = df["iav"].to_numpy(float)
    st = good & (iav <= np.nanquantile(iav[crop], CUT)) & ref_rule(df)
    if st.sum() < MIN_STABLE:
        return f"only {st.sum()} stable naturals (< {MIN_STABLE})"
    def pool(Zp, xyp):
        return (np.ascontiguousarray(Zp, np.float32), xyp, cKDTree(xyp))
    if final:
        m.pools["good"] = pool(Z[st], xy[st])
        m.pools["conv"] = pool(Z[bad], xy[bad])
        m.info = {"bioregion": b, "year": year, "n_good": int(good.sum()), "n_stable": int(st.sum()),
                  "n_conv": int(bad.sum()), "n_crop": int(crop.sum()), "terms": ["conv"], "final": True,
                  "skip_reason": SKIP.get(b, "")}
        return m
    keep_o = (N["role"].to_numpy() == "good") & (N["bioregion_id"].to_numpy() != b)
    oth = N[keep_o].reset_index(drop=True)
    Zo = (unit_rows((oth_u[keep_o] - m.mu) @ m.W) if oth_u is not None
          else m.whiten(oth[EMB].to_numpy(np.float32)))
    if CONFIG == "oct24":
        sel, _ = oc.select_other(b, Z[good], oth, Zo, N.attrs["adj"], np.random.default_rng([lib.SEED, b]))
        ia = sel["D10_adj"]
    else:   # adjacent-bioregion naturals >= ADJ_KM from their boundary, as v8/bo/stage1_eval.adj_select
        bid = oth["bioregion_id"].to_numpy().astype(int)
        ia = np.flatnonzero(np.isin(bid, list(N.attrs["adj"].get(int(b), set())))
                            & (oth["core_km"].to_numpy() >= ADJ_KM))
        if len(ia) > ADJ_CAP:
            ia = np.sort(np.random.default_rng([lib.SEED, b]).choice(ia, ADJ_CAP, replace=False))
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    m.pools["good"] = pool(Z[st], xy[st])
    m.pools["conv"] = pool(Z[bad], xy[bad])
    if len(ia) >= MIN_ADJ:
        m.pools["adj"] = pool(Zo[ia], oth[["x", "y"]].to_numpy()[ia])
    if core.sum() >= MIN_NIAPS:
        m.pools["niaps"] = pool(Z[core], xy[core])
    m.info = {"bioregion": b, "year": year, "n_good": int(good.sum()), "n_stable": int(st.sum()),
              "n_conv": int(bad.sum()), "n_crop": int(crop.sum()), "n_adj": int(len(ia)),
              "n_niaps_core": int(core.sum()), "terms": [p for p in ("conv", "adj", "niaps") if p in m.pools],
              "skip_reason": SKIP.get(b, "")}
    return m


def knn_mean(Zq, xyq, pool, tq=None, k=None):
    """Mean cosine distance to the k (default K) nearest pool rows, refs within EXCL of the probe excluded;
    NaN where fewer than k refs remain."""
    k = K if k is None else int(k)
    Zr, xyr, tr = pool
    out = np.empty(len(Zq), np.float32)
    ZrT = np.ascontiguousarray(Zr.T)
    for s in range(0, len(Zq), CHUNK):
        q = slice(s, s + CHUNK)
        S = Zq[q] @ ZrT
        ex = cKDTree(xyq[q]).sparse_distance_matrix(tr, EXCL, output_type="ndarray")
        n_ex = np.zeros(S.shape[0], np.int64)
        if len(ex):
            S[ex["i"], ex["j"]] = -2.0
            n_ex = np.bincount(ex["i"], minlength=S.shape[0])
        r = _kernels.topk_mean_rows(S, k)
        r[(S.shape[1] - n_ex) < k] = np.nan
        out[q] = r
    return out


def ratios(mG, mB):
    """Per-term DoR m_bad / (m_good + m_bad), in TERMS order."""
    return {t: mB[t] / (mG + mB[t] + lib.EPS) for t in TERMS if t in mB}


def combine(R, how=None, terms=TERMS):
    """Combine the per-term DoRs `R` (dict, from `ratios`) over `terms`. mean = arithmetic mean (the score up to
    2026-10-18), min = worst end-member (fuzzy AND), harm = harmonic mean. NaN in any term gives NaN."""
    T = [R[t] for t in terms if t in R]
    how = how or AGG
    if how == "mean":
        return np.mean(T, axis=0)
    if how == "min":
        return np.min(T, axis=0)
    if how.startswith("pmean"):   # power mean, exponent after "pmean" (bo/nested_eval_v3.combine_p)
        p = float(how[5:])
        X = np.maximum(np.stack(T).astype(np.float64), 1e-9)
        return (np.exp(np.mean(np.log(X), axis=0)) if abs(p) < 1e-9 else np.mean(X ** p, axis=0) ** (1.0 / p))
    if how == "harm":
        return len(T) / np.sum([1.0 / np.maximum(x, lib.EPS) for x in T], axis=0)
    raise ValueError(how)


def score(m: Model, X, xy, whitened=False, parts=False, how=None):
    """DoR per probe (float32), terms combined with `how` (default AGG); with `parts`, also the per-term DoRs
    and m_good."""
    Zq = np.ascontiguousarray(X if whitened else m.whiten(X), np.float32)
    xy = np.asarray(xy, float)
    mG = knn_mean(Zq, xy, m.pools["good"])
    terms = ratios(mG, {t: knn_mean(Zq, xy, m.pools[t]) for t in TERMS if t in m.pools})
    dor = combine(terms, how).astype(np.float32)
    return (dor, terms, mG) if parts else dor


def score_final(m: Model, X, xy, whitened=False):
    """Raw final v8 score = the full three-term DoR (`score`), float32."""
    return score(m, X, xy, whitened=whitened)


def score_conv(m: Model, X, xy, whitened=False):
    """Converted-land DoR only (identical arithmetic to score(...)'s "conv" term); works with final=True models."""
    Zq = np.ascontiguousarray(X if whitened else m.whiten(X), np.float32)
    xy = np.asarray(xy, float)
    mG = knn_mean(Zq, xy, m.pools["good"])
    mB = knn_mean(Zq, xy, m.pools["conv"])
    return mB / (mG + mB + lib.EPS)


def fit_final_calibration(year: int, C: pd.DataFrame | None = None) -> dict:
    """National HCAS-spline knots from the national sample's raw v8 scores (reported bioregions). `C` (pid, role,
    bioregion_id, cultivated_test, dor) = those scores; default results/national_scored_<year>.parquet (28_)."""
    if C is None:
        C = pd.read_parquet(lib.HERE / "results" / f"national_scored_{year}.parquet",
                            columns=["pid", "role", "bioregion_id", "cultivated_test", "dor"])
    C = C[["pid", "role", "bioregion_id", "cultivated_test", "dor"]]
    C = with_old_dist(C.merge(pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet",
                                              columns=["pid", "iav"]), on="pid"))
    C = C[~C["bioregion_id"].isin(list(SKIP)) & C["dor"].notna()].reset_index(drop=True)
    crop = (C.role == "bad") & C.cultivated_test.astype(bool)
    stable = np.zeros(len(C), bool)
    for _, d in C.groupby("bioregion_id"):
        cut = np.nanquantile(d.loc[crop[d.index], "iav"], CUT)
        stable[d.index[(d.role == "good") & (d.iav <= cut) & ref_rule(d)]] = True
    x = [float(C.dor.quantile(0.001)), float(C.loc[C.role == "bad", "dor"].median()),
         float(C.loc[stable, "dor"].median()), float(C.dor.quantile(0.999))]
    out = {"year": year, "aggregation": AGG, "config": CONFIG, "settings": _C, "x_values": x, "y_values": list(hcas_calib.Y_DEFAULT),
           "method": "ClassicHCAS calibrate(): splinefun monoH.FC, clipped to [0, 1]",
           "score": f"full v8 DoR ({AGG} of conv, adjacent-bioregion and NIAPS DoRs; reads national_scored_<year>, which must be scored with the same AGG)",
           "knots": "0.1st pct, median cropland+built-up, median stable naturals, 99.9th pct (national sample, "
                    "reported bioregions)", "n_points": int(len(C)), "n_stable": int(stable.sum())}
    (lib.HERE / "results" / f"v8_final_calibration_{year}.json").write_text(__import__("json").dumps(out, indent=1))
    return out


def calibrate_final(raw, year: int):
    """Final v8 score in 0..1 from the raw (three-term) v8 DoR, with that year's national knots."""
    k = __import__("json").loads((lib.HERE / "results" / f"v8_final_calibration_{year}.json").read_text())
    if k.get("aggregation", "mean") != AGG:
        raise ValueError(f"v8_final_calibration_{year}.json knots are for {k.get('aggregation', 'mean')!r}, AGG is "
                         f"{AGG!r}: rescore national_scored_{year} and rerun fit_final_calibration")
    return hcas_calib.calibrate(np.asarray(raw, float), k["x_values"], k["y_values"]).astype(np.float32)


def check(N, b=40, year=2022, n=3000):
    """This scorer vs the evaluation path (12_other_cores.topk / mk / dor) on the same pools."""
    m = build(N, b, year)
    df = N[N["bioregion_id"] == b].reset_index(drop=True)
    rng = np.random.default_rng(0)
    i = rng.choice(len(df), min(n, len(df)), replace=False)
    X, xy = df[EMB].to_numpy(np.float32)[i], df[["x", "y"]].to_numpy()[i]
    Zq = m.whiten(X)
    a = score(m, Zq, xy, whitened=True)
    mG = oc.mk(oc.topk(Zq, xy, m.pools["good"][0], m.pools["good"][1]))
    ts = [oc.dor(mG, oc.mk(oc.topk(Zq, xy, m.pools[t][0], m.pools[t][1]))) for t in m.info["terms"]]
    ref = combine(dict(zip(m.info["terms"], ts)))
    d = np.abs(a - ref)
    return {"bioregion": b, "n": len(i), "max_abs_diff": float(np.nanmax(d)),
            "nan_mismatch": int((np.isnan(a) != np.isnan(ref)).sum())}
