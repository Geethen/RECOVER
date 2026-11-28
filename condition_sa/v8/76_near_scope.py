"""2026-11-12 (user): the reported scope is now the bioregion scope (deploy.REPORT_SCOPE = "bio"). This script is a
scope COMPARISON of two hybrid rules (local ring, else bioregion), so it stays on the hybrid class (cls_hyb) on
purpose, whatever REPORT_SCOPE is; "deployed" below means the former hybrid headline, now a sensitivity analysis.

Deployed scope (local ring 8-50 km, else bioregion) against the "near" scope (41_v8_local.py with V8_NEAR=1:
ring from just beyond the 3 km exclusion, 4 km, widening to 500 km; bioregion as the fallback) (user, 2026-11-07).
Same population and reported bioregions as 73_ / 75_. Both keep the 3 km old-field rule, the stability rule,
k = 25 and the 3 km exclusion around the scored pixel.
Reports: class shares of all scored old fields and of positive-trend land, per biome; share of area with a local
score and the ring radius it used; out-of-sample-free class rates of the national sample at the thresholds
(stable references near-natural, cropland severely degraded); the per-bioregion thresholds.
Output: results/near_scope.json. Run: pixi run python v8/76_near_scope.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import lib

R = lib.HERE / "results"
_s = importlib.util.spec_from_file_location("tw", lib.HERE / "73_trend_within_bioregion.py")
tw = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tw)
hs = tw.hs
SC = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]
HA = 0.09


def summary(d, cls, rkm):
    out = {"all": hs.shares(cls), "positive-trend land": hs.shares(cls[d.pos.to_numpy()])}
    loc = np.isfinite(rkm)
    out["local_share_area"] = round(float(loc.mean()), 4)
    out["local_share_positive_trend"] = round(float(loc[d.pos.to_numpy()].mean()), 4)
    r = rkm[loc]
    out["ring_km_quantiles"] = {q: float(np.quantile(r, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(r) else {}
    out["ring_km_area_share"] = {str(k): round(float(v), 4) for k, v in
                                 pd.Series(rkm).fillna(-1).value_counts(normalize=True).sort_index().items()}
    b = d.bioregion_id.astype(int).map(hs.pc.BIOME).fillna("other").to_numpy()
    out["by_biome"] = {g: hs.shares(cls[b == g]) for g in sorted(set(b))}
    out["by_biome_positive_trend"] = {g: hs.shares(cls[(b == g) & d.pos.to_numpy()]) for g in sorted(set(b))}
    return out


def national_rates(tag):
    pre = f"{tag}_" if tag else ""
    C = pd.read_parquet(R / f"{pre}v8_local_national_2022.parquet")
    thr = json.loads((R / f"{pre}v8_local_thresholds_2022.json").read_text())
    C = hs.add_hybrid(C, thr)
    C = C[~C.bioregion_id.isin(hs.SKIP)]
    st = C["stable"].astype(bool) if "stable" in C else None
    crop = (C.role == "bad") & C.cultivated_test.astype(bool) if "cultivated_test" in C else (C.role == "bad")
    o = {"local_share_sample": round(float((C.cls_loc != "no_data").mean()), 4)}
    if st is not None:
        o["stable_near_natural"] = round(float((C.loc[st, "cls_hyb"] == "good").mean()), 4)
    o["cropland_severe"] = round(float((C.loc[crop, "cls_hyb"] == "poor").mean()), 4)
    o["thresholds"] = thr
    return o


def main():
    d = tw.load().reset_index(drop=True)
    base = hs.read_px("v8_local/2022_*.parquet", ["pid", "r_km"]).set_index("pid")["r_km"]
    out = {"deployed (8-50 km ring, else bioregion)": summary(d, d.cls_hyb.to_numpy(), base.reindex(d.pid).to_numpy(float))}
    f = R / "near_v8_local_thresholds_2022.json"
    s = hs.read_px("v8_local_near/near_2022_*.parquet", ["pid", "bioregion_id", "r_km"] + SC)
    s = hs.add_hybrid(s, json.loads(f.read_text())).set_index("pid")
    c = s["cls_hyb"].reindex(d.pid).to_numpy()
    c = np.where(pd.isna(c), "no_data", c)
    out["near (ring from 4 km, else bioregion)"] = summary(d, c, s["r_km"].reindex(d.pid).to_numpy(float))
    # pixels whose class changes
    a = d.cls_hyb.to_numpy()
    out["class_change"] = pd.crosstab(pd.Series(a, name="deployed"), pd.Series(c, name="near"),
                                      normalize="all").round(4).to_dict()
    for name, tag in (("deployed", ""), ("near", "near")):
        try:
            out[f"national_sample_{name}"] = national_rates(tag)
        except Exception as e:     # noqa: BLE001
            out[f"national_sample_{name}"] = f"error: {e}"
    (R / "near_scope.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "thresholds"})
                      for k, v in out.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
