"""How many thicket expert points (and SBAPP training plots) fall on old fields? (user, 2026-11-07; Steph's question
in Section 2.8.) Old fields = every pixel of the old-field layer (30 m centres, national/data/aef/abandoned/
points.parquet). A point is on an old field when the nearest old-field pixel centre is within 15 m (inside the
pixel) -- 21.2 m (half-diagonal) is also given. The SANLC 2022 class of that pixel says whether the field was
re-converted. Output: results/expert_on_oldfields.json. Run: pixi run python v8/76_expert_on_oldfields.py
"""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import lib

P = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                    columns=["x", "y", "sanlc_2022"])
tree = cKDTree(P[["x", "y"]].to_numpy())
T = pd.read_parquet(lib.HERE / "data" / "test_points.parquet")[["pid", "consensus", "efg", "x", "y"]]
S = pd.read_parquet(lib.HERE / "data" / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
S = S[S["set"].astype(str).str.contains("sbapp|train|plot", case=False, regex=True)] if "set" in S else S
out = {"n_oldfield_pixels": len(P), "sets_in_points_parquet": pd.read_parquet(
    lib.HERE / "data" / "points.parquet", columns=["set"])["set"].value_counts().to_dict()}
for name, D, c in (("expert_test_points", T, "consensus"), ("training_plots", S, "cls")):
    d, i = tree.query(D[["x", "y"]].to_numpy(), distance_upper_bound=5000, workers=-1)
    on = d <= 15.0
    s22 = np.where(on, P.sanlc_2022.to_numpy()[np.minimum(i, len(P) - 1)], -1)
    o = {"n": len(D), "on_oldfield_15m": int(on.sum()), "on_oldfield_21m": int((d <= 21.22).sum()),
         "within_100m": int((d <= 100).sum()), "within_3km": int((d <= 3000).sum()),
         "on_oldfield_not_reconverted": int((on & np.isin(s22, [1, 2])).sum()),
         "on_oldfield_by_class": D.loc[on, c].astype(str).value_counts().to_dict(),
         "class_counts": D[c].astype(str).value_counts().to_dict(),
         "within_3km_by_class": D.loc[d <= 3000, c].astype(str).value_counts().to_dict()}
    out[name] = o
(lib.HERE / "results" / "expert_on_oldfields.json").write_text(json.dumps(out, indent=1, default=int))
print(json.dumps(out, indent=1, default=int))
