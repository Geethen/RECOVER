"""Scores the thicket expert points with the deployed DoR in 2022 and 2025 and ranks them against the expert classes.

Probes: the independent expert-consensus test points (intact / moderate / severe; the 305 points the experts
called "transformed" are kept as a control) and the 2,353 SBAPP random-forest training plots, each with the
embedding of the scoring year. Every probe is scored with the Albany Thicket (bioregion 20) model of
`common/scorer.py` built from the national sample of that year (contemporaneous pools), with the deployed
settings. The value stored under "published_deployed_J_test_2022" (0.724) was obtained with the thicket-block
pools, so the 2022 value written here is a re-run under the national design, not a copy.
J = mean over the three thicket types of the three class-pair AUCs (common/expert_metrics.Evaluator);
the 2025 - 2022 difference comes with a paired 5 km-cell bootstrap (common/expert_metrics.paired_boot).

Inputs: data/points/test_points.parquet, points.parquet, emb_<year>.parquet, and the national sample
  that scorer.national loads (data/points/).
Outputs: results/expert_years.json, results/expert_years_scores.parquet, results/figures/expert_years.png
Run: pixi run python workflow/evaluation/expert_points.py
"""
import importlib.util
import json

import matplotlib
import numpy as np
import pandas as pd

import paths
import scorer
import shared
from shared import EMB

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

import expert_metrics as a1  # noqa: E402
YEARS, B = (2022, 2025), 20
ORDER = ["intact", "moderate", "severe", "transformed"]

T = pd.read_parquet(paths.POINTS / "test_points.parquet")[["pid", "consensus", "efg", "x", "y"]]
T["set"] = "test"
P = pd.read_parquet(paths.POINTS / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
P = P[P["set"] == "plot"].rename(columns={"cls": "consensus"}).assign(set="train")
probes = pd.concat([T, P], ignore_index=True)
probes["efg"] = probes["efg"].fillna("NA")
res, rows = {}, []
for y in YEARS:
    N = scorer.national(y)
    m = scorer.build(N, B, y)
    E = pd.read_parquet(paths.POINTS / f"emb_{y}.parquet")
    q = probes.merge(E, on="pid", how="inner")
    dor, terms, mG = scorer.score(m, q[EMB].to_numpy(np.float32), q[["x", "y"]].to_numpy(), parts=True)
    q = q.drop(columns=EMB).assign(year=y, dor=dor, **{f"dor_{t}": v for t, v in terms.items()})
    rows.append(q)
    out = {"model": m.info, "n_probes": int(len(q))}
    for st in ("test", "train"):
        z = q[q["set"] == st]
        ev = a1.Evaluator(z["consensus"].to_numpy(), z["efg"].to_numpy())
        tab = ev.table(z["dor"].to_numpy())
        out[st] = {"J": ev.J(z["dor"].to_numpy()),
                   **{f"{p[0][:3]}_{p[1][:3]}": float(np.nanmean([tab[(t, p)] for t in a1.TYPES])) for p in a1.PAIRS},
                   **{t: float(np.nanmean([tab[(t, p)] for p in a1.PAIRS])) for t in a1.TYPES},
                   "median_by_class": z.groupby("consensus")["dor"].median().round(4).to_dict()}
    tt = q[q["set"] == "test"]
    out["test"]["auc_severe_vs_transformed"] = float(a1.auc(tt.loc[tt.consensus == "severe", "dor"].to_numpy(),
                                                            tt.loc[tt.consensus == "transformed", "dor"].to_numpy()))
    res[str(y)] = out
    print(y, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["test"].items()}), flush=True)

S = pd.concat(rows, ignore_index=True)
S.to_parquet(paths.RESULTS / "expert_years_scores.parquet", index=False)
w = S[S["set"] == "test"].pivot_table(index=["pid", "consensus", "efg", "x", "y"], columns="year", values="dor").reset_index()
w = w[w["consensus"].isin(shared.CLS)].dropna()
res["test_2025_minus_2022"] = a1.paired_boot(w["consensus"].to_numpy(), w["efg"].to_numpy(), w[["x", "y"]].to_numpy(),
                                             w[2025].to_numpy(), w[2022].to_numpy())
res["test_rank_corr_2022_2025"] = float(w[[2022, 2025]].corr("spearman").iloc[0, 1])
res["published_deployed_J_test_2022"] = 0.724
(paths.RESULTS / "expert_years.json").write_text(json.dumps(res, indent=1, default=float))
print("2025 - 2022 test J:", res["test_2025_minus_2022"]["all"], "rank corr", round(res["test_rank_corr_2022_2025"], 3))

# figure: DoR by expert class, per thicket type, both years
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
tst = S[S["set"] == "test"]
for a, t in zip(ax, a1.TYPES):
    for j, y in enumerate(YEARS):
        z = tst[tst["efg"] == t]
        data = [z.loc[(z.year == y) & (z.consensus == c), "dor"].dropna() for c in ORDER]
        pos = np.arange(len(ORDER)) + (j - 0.5) * 0.36
        bp = a.boxplot(data, positions=pos, widths=0.32, patch_artist=True, showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor(["#9db4d6", "#2a5aa0"][j])
    a.set_xticks(range(len(ORDER)), ORDER)
    a.set_title(f"{t}  (J {res['2022']['test'][t]:.2f} -> {res['2025']['test'][t]:.2f})")
ax[0].set_ylabel("condition score (DoR)")
ax[0].legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in ("#9db4d6", "#2a5aa0")], ["2022", "2025"], loc="lower left")
fig.suptitle("Condition score vs expert thicket condition (independent test points)")
fig.tight_layout()
(paths.FIGURES).mkdir(exist_ok=True)
fig.savefig(paths.FIGURES / "expert_years.png", dpi=150)
