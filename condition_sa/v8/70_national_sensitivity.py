"""National condition shares under each sensitivity setting (user, 2026-11-07; reviewers: the headline is now the
national share, but the sensitivity analyses were reported for positive-trend land only).

Same population, scope and reported bioregions as 57_hybrid_scope.py / 61_ecology_summaries.py, 2022. No scores are
recomputed; every run is an existing 41_ output. The scope of every row is the reported scope deploy.REPORT_SCOPE
(2026-11-12, user: bioregion "bio"; before that the hybrid "hyb" = local score where the pixel has one, else
bioregion; V8_REPORT_SCOPE=hyb restores it, with the old "bioregion-wide references" row).
  deployed                 : stable reference, 3 km old-field rule, three contrast pools, in-sample thresholds
  bioregion-wide           : cls_bio for every pixel (no local radius); with scope bio it equals "deployed", so the
                             comparison row is then the hybrid ("local references where available")
  all untransformed ref    : V8_ALL_NATURALS=1 run (refitted thresholds)
  no invaded pool          : V8_NO_NIAPS run (refitted thresholds)
  no old-field rule        : V8_NO_OLDRULE=1 run (refitted thresholds)
  out-of-fold thresholds   : lowest / highest of the 5 block-fold thresholds per bioregion (as 57_)
  threshold shift          : deployed threshold +- 0.01 / 0.02 raw DoR units
Also: which contrast pool set the DoR (lowest sub-score), nationally and per biome.
Output: results/national_sensitivity.json. Run: pixi run python v8/70_national_sensitivity.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import deploy
import lib

RS = deploy.REPORT_SCOPE      # reported class scope (bio since 2026-11-12; hyb = sensitivity)
R = lib.HERE / "results"
_s = importlib.util.spec_from_file_location("es", lib.HERE / "61_ecology_summaries.py")
es = importlib.util.module_from_spec(_s)
_s.loader.exec_module(es)
hs = es.hs
SC = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]


def run_cls(pattern, thr_file):
    s = hs.read_px(pattern, ["pid", "bioregion_id"] + SC)
    s = hs.add_hybrid(s, json.loads((R / thr_file).read_text()))
    return s.set_index("pid")["cls_rep"]


def fold_thresholds():
    """Per bioregion and scope, the 5 block-fold Youden thresholds (copy of the 57_ procedure)."""
    thr = json.loads((R / "v8_local_thresholds_2022.json").read_text())
    C = pd.read_parquet(R / "v8_local_national_2022.parquet",
                        columns=["pid", "role", "bioregion_id", "stable"] + SC)
    C = C.merge(pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "block"]), on="pid")
    C = C[~C.bioregion_id.isin(hs.SKIP) & C.dor_bio.notna()].reset_index(drop=True)
    C = hs.add_hybrid(C, thr)
    rng = np.random.default_rng(lib.SEED)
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
    for name, pat, tf in (("all untransformed reference", "v8_local_allnat/allnat_2022_*.parquet",
                           "allnat_v8_local_thresholds_2022.json"),
                          ("no invaded contrast pool", "v8_local_noniaps/noniaps_2022_*.parquet",
                           "noniaps_v8_local_thresholds_2022.json"),
                          ("no 3 km old-field rule", "v8_local_noold/noold_2022_*.parquet",
                           "noold_v8_local_thresholds_2022.json")):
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
    import deploy
    return deploy.CAVEAT.keys()


if __name__ == "__main__":
    main()
