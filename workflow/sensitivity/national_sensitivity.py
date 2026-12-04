"""National condition shares under each sensitivity setting.

The headline is the national share, so each sensitivity analysis is also reported nationally (not for positive-trend
land only). Same population, scope and reported bioregions as numbers/headline_numbers.py and
numbers/ecology_summaries.py, 2022. No scores are recomputed; every run is an existing output of
scoring/score_oldfields.py. The scope of every row is the reported scope scorer.REPORT_SCOPE (bioregion "bio";
DOR_REPORT_SCOPE=hyb gives the hybrid "local where available, else bioregion", with a "bioregion-wide references" row).
  deployed                 : stable reference, 2 km old-field buffer, three contrast pools, in-sample thresholds
  bioregion-wide           : cls_bio for every pixel (no local radius); with scope bio it equals "deployed", so the
                             comparison row is then the hybrid ("local references where available")
  all untransformed ref    : DOR_ALL_NATURALS=1 run (refitted thresholds)
  no invaded pool          : the noniaps_ files every main run writes (refitted thresholds)
  no old-field buffer      : DOR_NO_OLDRULE=1 run (refitted thresholds)
  all untransformed ref, no old-field buffer: DOR_ALL_NATURALS=1 DOR_NO_OLDRULE=1 run (refitted thresholds)
  out-of-fold thresholds   : lowest / highest of the 5 block-fold thresholds per bioregion (as in headline_numbers.py)
  threshold shift          : deployed threshold +- 0.01 / 0.02 raw DoR units
Also: which contrast pool set the DoR (lowest sub-score), nationally and per biome.

Inputs: results/oldfield_scores*/ (main and sensitivity runs), results/oldfield_scores_national_2022.parquet,
        data/points/national_points_v3.parquet
Outputs: results/national_sensitivity.json
Run: pixi run python workflow/sensitivity/national_sensitivity.py
"""
import json

import numpy as np
import pandas as pd

import paths
import scorer
import shared

RS = scorer.REPORT_SCOPE      # reported class scope (bio; hyb = sensitivity)
R = paths.RESULTS
es = paths.load_script("numbers/ecology_summaries.py", "es")
hs = es.hs
SC = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]


def run_cls(pattern, thr_file):
    s = hs.read_px(pattern, ["pid", "bioregion_id"] + SC)
    s = hs.add_hybrid(s, json.loads((R / thr_file).read_text()))
    return s.set_index("pid")["cls_rep"]


def fold_thresholds():
    """Per bioregion and scope, the 5 block-fold Youden thresholds (same procedure as numbers/headline_numbers.py)."""
    thr = json.loads((R / "oldfield_scores_thresholds_2022.json").read_text())
    C = pd.read_parquet(R / "oldfield_scores_national_2022.parquet",
                        columns=["pid", "role", "bioregion_id", "stable"] + SC)
    C = C.merge(pd.read_parquet(paths.POINTS / "national_points_v3.parquet", columns=["pid", "block"]), on="pid")
    C = C[~C.bioregion_id.isin(hs.SKIP) & C.dor_bio.notna()].reset_index(drop=True)
    C = hs.add_hybrid(C, thr)
    rng = np.random.default_rng(shared.SEED)
    blocks = C.block.astype(str).unique()
    fold_of = dict(zip(blocks, rng.integers(0, 5, len(blocks))))
    C["fold"] = C.block.astype(str).map(fold_of)
    keep = (C.stable | (C.role == "bad")).to_numpy()
    out = {"bio": {}, "loc": {}}
    for b, g in C[keep].groupby("bioregion_id"):
        for s_ in ("bio", "loc"):
            out[s_][int(b)] = [hs.youden(g[g.fold != f][f"dor_{s_}"].to_numpy(float),
                                         g[g.fold != f].stable.to_numpy()) for f in range(5)]
    return out


def main():
    d = es.load()
    d = d[d.reported].reset_index(drop=True)
    pid = d.pid
    out = {"population_kha": round(len(d) * hs.HA / 1e3, 1)}
    cls = {"deployed": d.cls_rep_2022.to_numpy()}
    if RS == "hyb":
        cls["bioregion-wide references"] = d.cls_bio_2022.to_numpy()
    else:     # scope comparison row: the other scope (hybrid when the report scope is bio)
        cls["local references where available (hybrid)"] = d.cls_hyb_2022.to_numpy()
    for name, pat, tf in (("all untransformed reference", "oldfield_scores_allnat/allnat_2022_*.parquet",
                           "allnat_oldfield_scores_thresholds_2022.json"),
                          ("no invaded contrast pool", "oldfield_scores_noniaps/noniaps_2022_*.parquet",
                           "noniaps_oldfield_scores_thresholds_2022.json"),
                          ("no old-field buffer", "oldfield_scores_noold/noold_2022_*.parquet",
                           "noold_oldfield_scores_thresholds_2022.json"),
                          ("all untransformed reference, no old-field buffer",
                           "oldfield_scores_allnat_noold/noold_allnat_2022_*.parquet",
                           "noold_allnat_oldfield_scores_thresholds_2022.json")):
        c = run_cls(pat, tf).reindex(pid).to_numpy()
        cls[name] = np.where(pd.isna(c), "no_data", c)
    ft = fold_thresholds()
    up = d.use_loc_2022.to_numpy() if RS == "hyb" else np.full(len(d), RS == "loc")   # pixels on the local threshold
    lo, hi, t0 = d.lo_rep_2022.to_numpy(float), d.hi_rep_2022.to_numpy(float), d.thr_rep_2022.to_numpy(float)
    tb = lambda s_, fn: d.bioregion_id.map(lambda b: fn(ft[s_].get(int(b), [np.nan]))
                                           if np.isfinite(ft[s_].get(int(b), [np.nan])).any() else np.nan
                                           ).to_numpy(float)
    cls["out-of-fold threshold, lowest"] = hs.classify(lo, hi, np.where(up, tb("loc", np.nanmin), tb("bio", np.nanmin)))
    cls["out-of-fold threshold, highest"] = hs.classify(lo, hi, np.where(up, tb("loc", np.nanmax),
                                                                         tb("bio", np.nanmax)))
    for dt in (-0.02, -0.01, 0.01, 0.02):
        cls[f"threshold {dt:+.2f}"] = hs.classify(lo, hi, t0 + dt)
    pos = d.pos.to_numpy()
    nocav = ~d.bioregion_id.isin(list(lib_caveat())).to_numpy()
    out["runs"] = {k: {"all": hs.shares(c), "positive-trend land": hs.shares(c[pos]),
                       "without caveat bioregions": hs.shares(c[nocav])} for k, c in cls.items()}
    ok = d.cls_rep_2022 != "no_data"
    out["setter_share"] = {"all": d.loc[ok, "setter"].value_counts(normalize=True).round(4).to_dict(),
                           "by_biome": {b: x.setter.value_counts(normalize=True).round(4).to_dict()
                                        for b, x in d[ok].groupby("biome")}}
    (R / "national_sensitivity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def lib_caveat():
    import scorer
    return scorer.CAVEAT.keys()


if __name__ == "__main__":
    main()
