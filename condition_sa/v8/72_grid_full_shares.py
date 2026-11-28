"""National and per-bioregion condition shares, deployed vs the V8_GRID_FULL=1 run (user, 2026-11-15: 240 m grid
points must meet criteria 1-3 like the other points). Same population and reported scope as 70_national_sensitivity.
Output: results/grid_full_shares.json. Run: pixi run python v8/72_grid_full_shares.py"""
import importlib.util, json
import numpy as np, pandas as pd
import lib
_s = importlib.util.spec_from_file_location("ns", lib.HERE / "70_national_sensitivity.py")
ns = importlib.util.module_from_spec(_s); _s.loader.exec_module(ns)
hs, es = ns.hs, ns.es
GRID = (15, 23, 68, 73, 76, 77)
d = es.load()
d = d[d.reported].reset_index(drop=True)
dep = d.cls_rep_2022.to_numpy()
c = ns.run_cls("v8_local_gridfull/gridfull_2022_*.parquet", "gridfull_v8_local_thresholds_2022.json").reindex(d.pid).to_numpy()
grf = np.where(pd.isna(c), "no_data", c)
pos = d.pos.to_numpy()
ing = d.bioregion_id.isin(GRID).to_numpy()
out = {"population_kha": round(len(d) * hs.HA / 1e3, 1),
       "national": {"deployed": hs.shares(dep), "grid_full": hs.shares(grf)},
       "positive_trend": {"deployed": hs.shares(dep[pos]), "grid_full": hs.shares(grf[pos])},
       "outside_grid_bioregions": {"deployed": hs.shares(dep[~ing]), "grid_full": hs.shares(grf[~ing])},
       "agreement_all": float((dep == grf).mean()), "agreement_outside_grid": float((dep[~ing] == grf[~ing]).mean()),
       "by_bioregion": {}}
thr0 = json.loads((lib.HERE / "results" / "v8_local_thresholds_2022.json").read_text())
thr1 = json.loads((lib.HERE / "results" / "gridfull_v8_local_thresholds_2022.json").read_text())
for b in GRID:
    m = (d.bioregion_id == b).to_numpy()
    out["by_bioregion"][b] = {"kha": round(m.sum() * hs.HA / 1e3, 1), "deployed": hs.shares(dep[m]),
                              "grid_full": hs.shares(grf[m]), "agreement": float((dep[m] == grf[m]).mean()) if m.any() else None,
                              "thr_bio": [thr0.get(str(b), {}).get("bio"), thr1.get(str(b), {}).get("bio")]}
(lib.HERE / "results" / "grid_full_shares.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
