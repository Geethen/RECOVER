"""Tables S1-S4 as CSV files for figures/supp_charts.py.

S1, S3, S4: parsed from results/supp_tables/table_s{1,3,4}.md (numbers/supp_tables_markdown.py).
S2: the eight rows of table_s2.md, plus the four rows that supp_tables_markdown.py does not write (no adjacent-bioregion
pool, stability cut at the 1st and 2nd percentile, invaded points allowed as references; from
results/extra_sensitivity.json, written by sensitivity/sensitivity_table.py), plus the positive-trend shares of the
setting without the four caveat bioregions (supp_tables_markdown.py leaves that cell empty; computed here from the
deployed classes, as sensitivity/national_sensitivity.py does for the all-old-fields cell).

Inputs: results/supp_tables/table_s{1..4}.md, results/extra_sensitivity.json
Outputs: results/supp_chart_tables/table_S{1..4}.csv
Run: pixi run python workflow/numbers/supp_tables_csv.py
"""
import csv
import json

import numpy as np

import paths
import scorer
import shared

R = paths.RESULTS
OUT = R / "supp_chart_tables"
MD = paths.RESULTS / "supp_tables"
OUT.mkdir(exist_ok=True)


def md_rows(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or set(line.replace("|", "").strip()) <= {"-", " "}:
            continue
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def write(name, rows):
    with open(OUT / f"table_{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(name, len(rows) - 1, "rows")


def pct(s):
    return f"{s['good'] * 100:.0f} / {s['indistinguishable'] * 100:.0f} / {s['poor'] * 100:.0f}"


def caveat_positive():
    ns = paths.load_script("sensitivity/national_sensitivity.py", "ns")
    d = ns.es.load()
    d = d[d.reported].reset_index(drop=True)
    keep = ~d.bioregion_id.isin(list(scorer.CAVEAT)).to_numpy() & d.pos.to_numpy()
    return ns.hs.shares(d.cls_rep_2022.to_numpy()[keep]), float(keep.sum() * ns.hs.HA / 1e3)


for n in ("1", "3", "4"):
    write({"1": "S1", "3": "S3", "4": "S4"}[n], md_rows(MD / f"table_s{n}.md"))
s2 = md_rows(MD / "table_s2.md")
hdr, body = s2[0], s2[1:]
ex = json.loads((R / "extra_sensitivity.json").read_text())
for lab, key in (("No adjacent-bioregion contrast pool", "no adjacent-bioregion pool"),
                 ("Stability cut at the 1st percentile of cropland", "stability cut at 1% of cropland"),
                 ("Stability cut at the 2nd percentile of cropland", "stability cut at 2% of cropland"),
                 ("Invaded points allowed as references", "invaded points allowed as references")):
    body.append([lab, pct(ex[key]["all"]), pct(ex[key]["positive-trend land"]), f"{ex[key]['positive-trend land']['area_kha']:,.0f}"])
sh, kha = caveat_positive()
for r in body:
    if r[0].startswith(("Without the four bioregions", "Without the six bioregions")):
        r[2], r[3] = pct(sh), f"{kha:,.0f}"
write("S2", [hdr] + body)
