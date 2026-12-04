"""Markdown versions of Tables S1-S4 for the article's supplement.

Reads results/table_s1.csv (numbers/table_s1.py), results/population_table.csv (numbers/population_table.py),
results/headline_numbers.json (numbers/headline_numbers.py), results/national_sensitivity.json
(sensitivity/national_sensitivity.py) and results/drivers.json (numbers/drivers.py). The main analysis is the reported
scope scorer.REPORT_SCOPE (bioregion "bio"); the scope row of Table S2 compares it with the other scope.

Outputs: results/supp_tables/table_s{1..4}.md
Run: pixi run python workflow/numbers/supp_tables_markdown.py
"""
import json
import sys

import numpy as np
import pandas as pd

import paths
import scorer
import shared

R = paths.RESULTS
OUT = paths.RESULTS / "supp_tables"
OUT.mkdir(parents=True, exist_ok=True)
BIOME_ORDER = ["Albany Thicket", "Azonal", "Desert", "Forest", "Fynbos", "Grassland", "Indian Ocean Coastal Belt",
               "Nama-Karoo", "Savanna", "Succulent Karoo"]


def f1(v):
    return "" if pd.isna(v) else f"{v:.1f}"


def f0(v):
    return "" if pd.isna(v) else f"{v:.0f}"


def f3(v):
    return "" if pd.isna(v) else f"{v:.3f}"


def f2(v):
    return "" if pd.isna(v) else f"{v:.2f}"


def stat(s):
    if s == "reported":
        return "Reported"
    if s.startswith("caveat"):
        return "Caveat: " + ("ESS < 0.3" if "effective" in s else "not in the nested evaluation" if "nested" in s else "< 20 old-field points")
    return "Not reported: " + ("< 25 reference points" if "stable" in s else "too few cropland or old-field points")


def s1():
    t = pd.read_csv(R / "table_s1.csv")
    p = pd.read_csv(R / "population_table.csv")
    t = p[["bioregion_id", "bioregion", "biome", "abandoned", "still_natural"]].merge(
        t.drop(columns=["bioregion", "biome", "abandoned", "still_natural"]), on="bioregion_id", how="left")
    t = t[(t.bioregion_id > 0) & (t.abandoned >= 0.05)].copy()
    t["bioregion"] = t.bioregion.str.replace(" Bioregion", "", regex=False)
    t.loc[t.bioregion_id == 38, "bioregion"] = "Bioregion 38"
    t["status"] = t.status.fillna("not reported: gate: too few cropland and/or abandoned points")
    t["bo"] = t.biome.map({b: i for i, b in enumerate(BIOME_ORDER)}).fillna(99)
    t = t.sort_values(["bo", "bioregion"])
    hdr = ("| Biome | Bioregion | Status | Old fields (kha) | Not re-converted (kha) | Scored (kha) | Local refs (%) "
           "| Near-natural / indeterminate / severely degraded (%) | Untransformed points | Stable (%) "
           "| Reference points (% of untransformed) | Invaded pool | Threshold, bioregion / local | AUC (95% CI) | ESS |")
    rows = [hdr, "|" + " --- |" * 15]
    for _, r in t.iterrows():
        s = stat(r.status)
        rep = not s.startswith("Not")
        cls = f"{f0(r.pct_near_natural)} / {f0(r.pct_indeterminate)} / {f0(r.pct_severely_degraded)}" if rep else ""
        auc = f"{f3(r.auc_twcv)} ({f3(r.ci_lo)}–{f3(r.ci_hi)})" if (pd.notna(r.auc_twcv) and rep) else ""
        thr = f"{f3(r.thr_bio_2022)} / {f3(r.thr_loc_2022) or '–'}" if rep else ""
        ref = f"{int(r.n_reference):,} ({f1(r.pct_reference)})" if pd.notna(r.n_reference) else ""
        inv = ("yes" if r.invaded_pool_used else "no") if pd.notna(r.invaded_pool_used) else ""
        nu = "" if pd.isna(r.n_untransformed) else f"{int(r.n_untransformed):,}"
        rows.append(f"| {r.biome} | {r.bioregion} | {s} | {f1(r.abandoned)} | {f1(r.still_natural)} | "
                    f"{f1(r.scored_kha) if rep else ''} | {f0(r.pct_local_refs) if rep else ''} | {cls} | "
                    f"{nu} | {f1(r.pct_stable)} | {ref} | {inv} | {thr} | {auc} | {f2(r.ess_frac) if rep else ''} |")
    (OUT / "table_s1.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def s4():
    d = json.loads((R / "drivers.json").read_text())["biomes"]
    cov = [("nat_2km", "Natural land within 2 km"), ("map_mm", "Rainfall"), ("mat_c", "Temperature"),
           ("fire_n", "Fire frequency"), ("slope_deg", "Slope")]
    rows = ["| Biome | Cells | Near-natural share | " + " | ".join(c[1] for c in cov) + " |", "|" + " --- |" * 8]
    for b in BIOME_ORDER:
        if b not in d or "glm_odds_ratio_per_sd" not in d[b]:
            continue
        v = d[b]
        o = v["glm_odds_ratio_per_sd"]
        cells = []
        for k, _ in cov:
            x = o.get(k)
            ok = x and x.get("or") is not None and np.isfinite(x["or"])
            cells.append(f"{x['or']:.2f} ({x['lo']:.2f}–{x['hi']:.2f})" if ok else "")
        rows.append(f"| {b} | {v['n_cells']:,} | {v['near_natural_share'] * 100:.0f}% | " + " | ".join(cells) + " |")
    (OUT / "table_s4.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def pct(s):
    return f"{s['good'] * 100:.0f} / {s['indistinguishable'] * 100:.0f} / {s['poor'] * 100:.0f}"


def s23():
    ns = json.loads((R / "national_sensitivity.json").read_text())["runs"]
    h = json.loads((R / "headline_numbers.json").read_text())[scorer.REPORT_SCOPE]
    rows = ["| Setting | All old fields: near-natural / indeterminate / severely degraded (%) | "
            "Positive-trend land (%) | Positive-trend area (kha) |", "|" + " --- |" * 4]
    pos0 = h["groups_2022"]["positive-trend land"]
    spec = [("Main analysis", "deployed", pos0),
            ("Trend test with autocorrelation correction (Hamed–Rao)", None, h["trend_traj_hr"]),
            ("Hamed–Rao test with false-discovery-rate control", None, h["trend_traj_hr_fdr"]),
            ("All untransformed points as reference", "all untransformed reference", None),
            ("All untransformed points as reference, without the old-field buffer",
             "all untransformed reference, no old-field buffer", None),
            ("No old-field buffer around reference points", "no old-field buffer", None),
            ("No invaded contrast pool", "no invaded contrast pool", None),
            ("Bioregion-wide references for every pixel", "bioregion-wide references", None)
            if scorer.REPORT_SCOPE == "hyb" else
            ("Local references where available, else bioregion (hybrid)",
             "local references where available (hybrid)", None)]
    for lab, key, posd in spec:
        a = pct(ns[key]["all"]) if key else "same as main analysis"
        q = posd or ns[key]["positive-trend land"]
        rows.append(f"| {lab} | {a} | {pct(q)} | {q['area_kha']:,.0f} |")
    a = ns["deployed"]["without caveat bioregions"]
    rows.append(f"| Without the six bioregions reported with a caveat | {pct(a)} | | |")
    (OUT / "table_s2.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = ["| Threshold | All old fields: near-natural / indeterminate / severely degraded (%) | "
            "Positive-trend land (%) |", "|" + " --- |" * 3]
    th = h["threshold"]
    for lab, key, pk in (("Lowest out-of-fold threshold of each bioregion", "out-of-fold threshold, lowest",
                          "fold_lowest"),
                         ("Highest out-of-fold threshold of each bioregion", "out-of-fold threshold, highest",
                          "fold_highest"),
                         ("Threshold − 0.02 DoR units", "threshold -0.02", "-0.020"),
                         ("Threshold − 0.01", "threshold -0.01", "-0.010"),
                         ("Main analysis", "deployed", "+0.000"),
                         ("Threshold + 0.01", "threshold +0.01", "+0.010"),
                         ("Threshold + 0.02", "threshold +0.02", "+0.020")):
        ps = th[pk] if pk.startswith("fold") else th["shift"][pk]
        rows.append(f"| {lab} | {pct(ns[key]['all'])} | {pct(ps)} |")
    (OUT / "table_s3.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # the tables use the minus sign and en dash
    s1()
    s4()
    if (R / "national_sensitivity.json").exists():
        s23()
    for f in sorted(OUT.glob("*.md")):
        print("=====", f.name)
        print(f.read_text(encoding="utf-8"))
