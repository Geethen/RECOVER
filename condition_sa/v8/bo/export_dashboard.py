"""Flatten v8/bo/runs/<stage>/trials.jsonl into one row per trial for the tracking dashboard.

Run: python v8/bo/export_dashboard.py <out.json>
"""
import json
import math
import sys
from pathlib import Path

BO = Path(__file__).resolve().parent
rows = []
for f in sorted((BO / "runs").glob("*/trials.jsonl")):
    stage = f.parent.name
    T = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    front = set(json.loads((f.parent / "front.json").read_text())) if (f.parent / "front.json").exists() else set()
    for t in T:
        r = {"stage": stage, "trial": t["trial"], "source": t.get("source"), "feasible": bool(t.get("feasible")),
             "pareto": t["trial"] in front, "hv": t.get("hv"), "seconds": t.get("seconds"),
             "finished": t.get("finished"), "error": (t.get("error") or "")[-300:] or None}
        r.update({f"p_{k}": v for k, v in t.get("params", {}).items()})
        r.update({f"o_{k}": v for k, v in t.get("objectives", {}).items()})
        r.update({f"h_{k}": v for k, v in t.get("holdout", {}).items()})
        r.update({f"c_{k}": v for k, v in t.get("constraints", {}).items()})
        rows.append(r)
fin = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v  # noqa: E731  NaN is not valid JSON
rows = [{k: fin(v) for k, v in r.items()} for r in rows]
Path(sys.argv[1]).write_text(json.dumps(rows, default=lambda x: None, allow_nan=False))
print(len(rows), "rows")
