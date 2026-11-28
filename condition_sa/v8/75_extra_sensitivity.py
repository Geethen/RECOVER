"""Table S2 rows for the decision-defence runs of 2026-11-07 (41_v8_local.py with V8_NOADJ=1, V8_CUT=0.01, V8_CUT=0.05):
class shares of all scored old fields and of positive-trend land, 2022, reported scope (deploy.REPORT_SCOPE: bioregion
since 2026-11-12, user; before that the hybrid "local else bioregion"; V8_REPORT_SCOPE=hyb restores it;
the runs' bioregion columns exist whichever scope is reported), same population and reported bioregions as 70_national_sensitivity.py (light 2022 loader of 73_).
Output: results/extra_sensitivity.json. Run: pixi run python v8/75_extra_sensitivity.py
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
RUNS = {"no adjacent-bioregion pool": "noadj", "stability cut at 1% of cropland": "cut010",
        "stability cut at 2% of cropland": "cut020",
        "invaded points allowed as references": "invref"}   # 2026-11-12: deployed cut is 5%, so 1% and 2% (and invref)


def main():
    d = tw.load().reset_index(drop=True)
    out = {"deployed": {"all": hs.shares(d.cls_rep), "positive-trend land": hs.shares(d.cls_rep[d.pos])}}
    for name, tag in RUNS.items():
        f = R / f"{tag}_v8_local_thresholds_2022.json"
        if not f.exists():
            out[name] = "missing"
            continue
        s = hs.read_px(f"v8_local_{tag}/{tag}_2022_*.parquet", ["pid", "bioregion_id"] + SC)
        s = hs.add_hybrid(s, json.loads(f.read_text())).set_index("pid")["cls_rep"]
        c = s.reindex(d.pid).to_numpy()
        c = np.where(pd.isna(c), "no_data", c)
        out[name] = {"all": hs.shares(c), "positive-trend land": hs.shares(c[d.pos.to_numpy()])}
    (R / "extra_sensitivity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
