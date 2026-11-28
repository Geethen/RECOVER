"""Discussion 4.2 (user, 2026-10-25): the stable and the all-untransformed reference WITHOUT the 3 km old-field rule,
on the post-fill2 population, to compare with the deployed runs that use the rule.

Inputs: 41_v8_local.py 2022 runs with V8_NO_OLDRULE=1 (results/v8_local_noold/, noold_v8_local_thresholds_2022.json)
and with V8_NO_OLDRULE=1 V8_ALL_NATURALS=1 (results/v8_local_allnat_noold/, noold_allnat_...). Same population, scope
and reported bioregions as 57_hybrid_scope.py. Scope = the reported scope deploy.REPORT_SCOPE (2026-11-12, user:
bioregion "bio"; before that the hybrid "hyb", local where available else bioregion; V8_REPORT_SCOPE=hyb).
Output: results/no_oldfield_rule.json. Run: pixi run python v8/64_no_oldfield_rule.py
"""
import importlib.util
import json

import numpy as np
import pandas as pd

import lib

R = lib.HERE / "results"
_s = importlib.util.spec_from_file_location("es", lib.HERE / "61_ecology_summaries.py")
es = importlib.util.module_from_spec(_s)
_s.loader.exec_module(es)
hs = es.hs
SC = ["dor_bio", "lo_bio", "hi_bio", "dor_loc", "lo_loc", "hi_loc"]


def cls(pattern, thr_file):
    s = hs.read_px(pattern, ["pid", "bioregion_id"] + SC)
    s = hs.add_hybrid(s, json.loads((R / thr_file).read_text()))
    return s.set_index("pid")["cls_rep"]


def main():
    d = es.load()
    d = d[d.reported]
    runs = {"stable, with rule": d.set_index("pid")["cls_rep_2022"],
            "stable, no rule": cls("v8_local_noold/noold_2022_*.parquet", "noold_v8_local_thresholds_2022.json"),
            "all untransformed, with rule": cls("v8_local_allnat/allnat_2022_*.parquet",
                                                "allnat_v8_local_thresholds_2022.json"),
            "all untransformed, no rule": cls("v8_local_allnat_noold/noold_allnat_2022_*.parquet",
                                              "noold_allnat_v8_local_thresholds_2022.json")}
    out = {}
    for k, c in runs.items():
        c = c.reindex(d.pid).to_numpy()
        c = np.where(pd.isna(c), "no_data", c)
        out[k] = {"positive-trend land": hs.shares(c[d.pos.to_numpy()]),
                  "no trend": hs.shares(c[(d.group == "stable").to_numpy()])}
    (R / "no_oldfield_rule.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
