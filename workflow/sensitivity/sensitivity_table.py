"""Rows of Table S2 for the extra decision-defence runs: no adjacent-bioregion pool, stability cut at 1% and 2%, invaded
points allowed as references.

Each run is scoring/score_oldfields.py with DOR_NOADJ=1, DOR_CUT=0.01, DOR_CUT=0.02 or invaded points allowed.
Output is the class shares of all scored old fields and of positive-trend land, 2022, in the reported scope
(scorer.REPORT_SCOPE: bioregion "bio"; DOR_REPORT_SCOPE=hyb gives the hybrid "local else bioregion"; the runs'
bioregion columns exist whichever scope is reported). Same population and reported bioregions as
sensitivity/national_sensitivity.py (light 2022 loader of sensitivity/trend_within_bioregion.py).

Inputs: results/<run>_oldfield_scores_thresholds_2022.json and the matching score files, plus the inputs of
        sensitivity/trend_within_bioregion.py
Outputs: results/extra_sensitivity.json
Run: pixi run python workflow/sensitivity/sensitivity_table.py
"""
import json

import numpy as np
import pandas as pd

import paths
import shared

R = paths.RESULTS
tw = paths.load_script("sensitivity/trend_within_bioregion.py", "tw")
hs = tw.hs
SC = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]
RUNS = {"no adjacent-bioregion pool": "noadj", "stability cut at 1% of cropland": "cut010",
        "stability cut at 2% of cropland": "cut020",
        "invaded points allowed as references": "invref"}   # the deployed cut is 5%, so 1% and 2% are the alternatives


def main():
    d = tw.load().reset_index(drop=True)
    out = {"deployed": {"all": hs.shares(d.cls_rep), "positive-trend land": hs.shares(d.cls_rep[d.pos])}}
    for name, tag in RUNS.items():
        f = R / f"{tag}_oldfield_scores_thresholds_2022.json"
        if not f.exists():
            out[name] = "missing"
            continue
        s = hs.read_px(f"oldfield_scores_{tag}/{tag}_2022_*.parquet", ["pid", "bioregion_id"] + SC)
        s = hs.add_hybrid(s, json.loads(f.read_text())).set_index("pid")["cls_rep"]
        c = s.reindex(d.pid).to_numpy()
        c = np.where(pd.isna(c), "no_data", c)
        out[name] = {"all": hs.shares(c), "positive-trend land": hs.shares(c[d.pos.to_numpy()])}
    (R / "extra_sensitivity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
