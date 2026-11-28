"""Robustness of the expert-M correlations: within the shared start settings and within each outer fold's proposals,
by k class, and leaving one fold out (user 2026-11-22, after the Codex review). Reads runs/nested_v3/expert_corr*.
Writes runs/nested_v3/expert_corr_groups.json. Run: pixi run python v8/bo/expert_corr_groups.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
RUN = Path(__file__).resolve().parent / "runs" / "nested_v3"
KEYS = ["k", "shrink", "cut", "old_km", "p", "adj_km", "geo_s"]
key = lambda P: json.dumps({k: round(float(P[k]), 4) for k in KEYS}, sort_keys=True)
src = {}
for f in ["shared"] + [f"fold{i}" for i in range(5)]:
    for line in (RUN / f"{f}.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "plots" in r:
                src.setdefault(key(r["params"]), f)
R = [json.loads(x) for x in (RUN / "expert_corr.jsonl").read_text().splitlines() if x.strip()]
rows = []
for r in R:
    reg = pd.DataFrame(r["regions"]); reg = reg[reg.bioregion != 20]
    rows.append({"src": src[r["key"]], "k": r["params"]["k"], "M_expert": r["expert"]["M"], "M_plot": r["plots_all"]["M"],
                 **{c: float(reg[c].dropna().median()) for c in ("auc_tr", "auc_inv_w", "auc_adj", "dec")}})
D = pd.DataFrame(rows)
C = ["M_plot", "auc_tr", "auc_inv_w", "auc_adj", "dec"]
def rho(d): return {c: round(float(spearmanr(d.M_expert, d[c]).statistic), 2) for c in C}
out = {"by_source": {s: {"n": int(len(g)), **rho(g)} for s, g in D.groupby("src")},
       "by_k": {lab: {"n": int(len(g)), **rho(g)} for lab, g in D.groupby(pd.cut(D.k, [0, 20, 35, 200], labels=["k<=20", "k21-35", "k>35"]), observed=True)},
       "leave_one_fold_out": {}}
folds = [f"fold{i}" for i in range(5)]
for f in folds:
    out["leave_one_fold_out"][f] = {"n": int((D.src != f).sum()), **rho(D[D.src != f])}
fo = [out["leave_one_fold_out"][f] for f in folds]
out["loo_range"] = {c: [min(x[c] for x in fo), max(x[c] for x in fo)] for c in C}
(RUN / "expert_corr_groups.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
