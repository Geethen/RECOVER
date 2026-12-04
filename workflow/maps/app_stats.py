"""Summary statistics per bioregion, biome and nation for the Earth Engine explorer app (results/map_layers/gee_load.js).

Uses the same pixel domain and class rules as export_layers.py (export_layers.load), so the shares match the COGs and
results/headline_numbers.json. Per region: area (kha), condition class shares and areas (reported, classed pixels
only), DoR histogram (20 bins, 0-1) with median and bioregion threshold, trajectory group areas, positive-trend area
(groups 1-3 on NIAPS = 0 pixels with a condition class, as headline_numbers.json reports it) and median GPP/SVH Theil-Sen slopes.

Output: results/map_layers/app_stats.json (compact; maps/build_app.py inserts it into gee_load.js as STATS)
Run: pixi run python workflow/maps/app_stats.py
"""
import json

import numpy as np
import pandas as pd

import paths
import scorer

el = paths.load_script("maps/export_layers.py", "el")
pc = paths.load_script("numbers/matrix_checks.py", "pc")

HA = el.HA
BINS = np.linspace(0, 1, 21)
GROUP_ORDER = ["both up", "GPP only", "height only", "invaded candidate", "stable", "degrading"]


def summarise(d):
    ok = d.reported & (d.cls != "no_data")
    c = d.loc[ok]
    cls_n = c.cls.value_counts()
    ncls = int(ok.sum())
    pos = d.group.isin(["both up", "GPP only", "height only"]) & (d.niaps == 0) & ok
    hist = np.histogram(c.dor.clip(0, 1), BINS)[0] if ncls else np.zeros(20, int)
    grp = d.group.value_counts()
    r = lambda x, k=3: None if x is None or not np.isfinite(x) else round(float(x), k)   # noqa: E731
    return {
        "kha": r(len(d) * HA / 1000, 1),
        "kha_classed": r(ncls * HA / 1000, 1),
        "cls_pct": [r(100 * cls_n.get(k, 0) / ncls, 1) if ncls else None for k in ("good", "indistinguishable", "poor")],
        "cls_kha": [r(cls_n.get(k, 0) * HA / 1000, 1) for k in ("good", "indistinguishable", "poor")],
        "dor_hist": [int(x) for x in hist],
        "dor_median": r(c.dor.median()) if ncls else None,
        "thr": r(c.thr.median()) if ncls and c.thr.nunique() == 1 else None,
        "grp_kha": [r(grp.get(g, 0) * HA / 1000, 1) for g in GROUP_ORDER],
        "pos_kha": r(pos.sum() * HA / 1000, 1),
        "gpp_slope_med": r(d.gpp_slope.median()),
        "svh_slope_med": r(d.svh_slope.median(), 5),
        "reported": bool(d.reported.any()),
    }


def main():
    d, *_ = el.load()
    d["biome"] = d.bioregion_id.astype(int).map(pc.BIOME).fillna("other")
    names = {b["id"]: b["name"] for b in json.loads((paths.EXTERNAL / "bioregions_30m.json").read_text())["bioregions"]}
    names.update(pd.read_csv(paths.DATA / "bioregion_names.csv").set_index("bioregion_id").bioregion.to_dict())
    names[0] = "Outside the bioregion map"
    out = {"national": summarise(d), "biome": {}, "bioregion": {}, "skip": sorted(int(b) for b in scorer.SKIP)}
    for b, g in d.groupby("biome"):
        out["biome"][b] = summarise(g)
    for b, g in d.groupby("bioregion_id"):
        s = summarise(g)
        s["name"] = names.get(int(b), f"Bioregion {int(b)}")
        s["biome"] = pc.BIOME.get(int(b), "other")
        out["bioregion"][str(int(b))] = s
    p = paths.RESULTS / "map_layers" / "app_stats.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    n = out["national"]
    print(f"wrote {p} ({p.stat().st_size / 1e3:.1f} kB); national {n['kha']} kha, classes % {n['cls_pct']}, "
          f"positive-trend {n['pos_kha']} kha; {len(out['bioregion'])} bioregions, {len(out['biome'])} biomes")


if __name__ == "__main__":
    main()
