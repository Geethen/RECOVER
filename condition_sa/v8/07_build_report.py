"""Build v8/report/v8_report.html from report/template.html + results/report_data.json."""
from __future__ import annotations

import json

import pandas as pd

import lib

R = lib.HERE / "results"
FIX = {"pill": "fixed", "cls": "p-win"}
NOT = {"pill": "not adopted", "cls": "p-no"}
NOTE = {"pill": "noted", "cls": "p-mixed"}

REVIEWS = [
    ["Codex 1", "3-class accuracy of label-using scores used cut points fitted on scores that had seen the held-out fold", FIX],
    ["Codex 1", "Expert metadata reached the plots' thicket group; expert locations shaped which blocks were extracted", NOTE],
    ["Codex 1 · agy 1", "LDA ignored the 3 km exclusion; axis anchors kept excluded rows", FIX],
    ["Codex 1", "Few-label run fitted cut points with all labels", FIX],
    ["Codex 1 · agy 1", "Plot references had no spatial buffer, national references had 3 km", FIX],
    ["Codex 1 · agy 1", "Two-stage pools could use excluded candidates", FIX],
    ["Codex 1 · agy 1", "Choosing the best of many configurations on the same plots is optimistic", FIX],
    ["Codex 1 · agy 1", "No guard against collapsed or inverted anchors", FIX],
    ["Codex 1", "Quantile ties in the forest-selected pools", FIX],
    ["agy 1", "West/east split used different meridians per pool", FIX],
    ["agy 1", "NIAPS raster sampled in the wrong CRS; undefined variable in cut-point search", NOT],
    ["agy 1", "Suggested drought persistence, tenure/protected areas, abiotic facets, texture", NOTE],
    ["Codex 2", "All fixes verified numerically; every table number reproduced from the saved scores", NOTE],
    ["Codex 2", "Cut points and the nested chooser still used plots within 3 km of the held-out fold", FIX],
    ["Codex 2", "Prose over-claimed: multi-year gain 'everywhere', local scope 'always worse', DoR 'most stable'", FIX],
    ["Codex 2", "Nested choice depends on the candidate set; with round-3 candidates Spearman 0.69, not 0.71", FIX],
    ["Codex 2", "Stability uses 2017–2025, i.e. years after a 2022 assessment", FIX],
    ["Codex 2", "Cohen's d depends on score shape; report a percentile-scale d next to it", FIX],
    ["Codex 2", "Second bad end helps arid and valley thicket, not mesic", FIX],
    ["Codex 2 · agy 2", "Stability could be pool size or reference composition: test matched random pools", FIX],
    ["agy 2", "Two axes: condition (stable vs variable naturals) and transformation (natural vs converted)", FIX],
    ["agy 2", "Joint space with the 2019→2022 drought-response vector", FIX],
    ["agy 2", "Stratify stable / variable selection by vegetation type or embedding cluster", NOTE],
    ["Codex 2", "Freeze the rules and test them on condition plots never used in this search", NOTE],
]
NEXT = [
    "Freeze the rules (stable quarter as the good end; converted + 10% most variable natural points as the bad end; DoR, k = 25) and test them on condition plots that played no part in this search, with stability judged on past years only.",
    "Stratify the stable / variable selection by vegetation type or embedding cluster before ranking, so open vegetation types are not dropped wholesale (agy); check mesic thicket and grassland, where inter-annual change can be natural.",
    "Where condition plots exist, use them only to pick national references (a forest on intact vs severe plots) and score with a Fisher line; 25 intact and 25 severe plots per vegetation type are enough to start.",
    "Report condition on two axes, transformation (natural vs converted) and condition within natural land (stable vs variable naturals), instead of one ratio; the single-ratio version loses severe-vs-converted separation when converted land leaves the bad end.",
    "Moderate thicket stays hard for every scorer (recall about 0.5); a 1-D score cannot do much better without a third reference end.",
]


def by_efg():
    sc = pd.read_parquet(R / "scores_2022.parquet")
    sc = sc[sc["cls"] != "converted"]
    cols = {"base": "global|all|conv|dor", "stable25": "global|stable_top25|conv|dor",
            "best": "global|stable50&mbadlr50|conv+unstable10|dor", "oracle_lda": "oracle_efg|labels|-|lda",
            "rf": "rf_efg|labels|-|p_intact"}
    out = []
    for e, g in sc.groupby("efg"):
        r = {"efg": e.replace("Thicket", " thicket"), "n": len(g)}
        for k, c in cols.items():
            r[k] = lib.metrics(g["cls"].to_numpy(), g[c].to_numpy())["rho3"]
        out.append(r)
    return out


def main():
    d = json.loads((R / "report_data.json").read_text())
    d["by_efg"] = by_efg()
    tpl = (lib.HERE / "report" / "template.html").read_text(encoding="utf8")
    html = (tpl.replace("__DATA__", json.dumps(d, separators=(",", ":"), default=float))
               .replace("__REVIEWS__", json.dumps(REVIEWS))
               .replace("__NEXT__", json.dumps(NEXT)))
    out = lib.HERE / "report" / "v8_report.html"
    out.write_text(html, encoding="utf8")
    print("wrote", out, f"{len(html) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
