"""Class changes of a raw 04 stand table against the 2026-09-26 run.

A raw table (SA_BENCH_OUT/stands.parquet) has DoR and CI but no class, so each
stand-year is classified with the OLD run's own per-stand threshold (the
thresholds of the new runs differ from it by < 2e-9) and the pipeline's own
`classify_condition`. Usage: class_changes_raw.py RAW_STANDS.parquet [label]
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
from condition.score import classify_condition  # noqa: E402

old = pd.read_parquet(ROOT / "_archive/outputs_old_20260926/data/condition.parquet")
new = pd.read_parquet(sys.argv[1])
label = sys.argv[2] if len(sys.argv) > 2 else Path(sys.argv[1]).parent.name
m = old.merge(new, on=["poly_id", "year"], suffixes=("", "_new"))
assert len(m) == len(old) == len(new)
out = {"label": label}
for s in ("local", "global"):
    cls = [classify_condition({"dor": d, "ci_lo": lo, "ci_hi": hi}, t)
           for d, lo, hi, t in zip(m[f"dor_{s}_new"], m[f"ci_lo_{s}_new"],
                                   m[f"ci_hi_{s}_new"], m[f"threshold_{s}"])]
    m[f"cls_{s}"] = cls
    ch = m[f"condition_{s}"] != m[f"cls_{s}"]
    flips = ch & m[f"condition_{s}"].isin(["good_condition", "poor_condition"]) \
        & m[f"cls_{s}"].isin(["good_condition", "poor_condition"])
    out[s] = {"n_changes": int(ch.sum()), "frac": float(ch.mean()),
              "good_poor_flips": int(flips.sum()),
              "by_role": m.loc[ch, "ref_role"].value_counts().to_dict(),
              "ci_lo_max_abs_diff": float((m[f"ci_lo_{s}"] - m[f"ci_lo_{s}_new"]).abs().max()),
              "ci_hi_max_abs_diff": float((m[f"ci_hi_{s}"] - m[f"ci_hi_{s}_new"]).abs().max())}
print(json.dumps(out, indent=1))
