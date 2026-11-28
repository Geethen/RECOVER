"""NIAPS flag: pixel centre vs a 3x3 window (2026-10-18), test on one bioregion plus the national line.

The paper flags a recovery candidate as invaded when the NIAPS 2023 raster (10 m mask resampled to 30 m) is 1
at the pixel centre. Reviewers asked whether a window rule changes the split. `points.parquet` already holds
`niaps_frac3` (share of the 3x3 window that is NIAPS, 14_abandoned_points.py). Rules compared:
  centre  niaps == 1 (deployed)
  any3    niaps_frac3 > 0      (any of the 9 cells)
  maj3    niaps_frac3 >= 5/9   (majority)
Per rule: invaded-candidate area and the 2022 bioregion-score class shares of invaded and not-flagged
candidates. Only the grouping changes; scores are untouched (the NIAPS bad pool uses national sample points).
Output: results/niaps_window_test.json. Run: pixi run python v8/52_niaps_window_test.py [bioregion_id]
"""
import importlib.util
import json
import sys

import pandas as pd

import deploy
import lib

_s = importlib.util.spec_from_file_location("pm", lib.HERE / "42_paper_matrix.py")
pm = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pm)
HA = pm.HA
RULES = {"centre": lambda d: d.niaps == 1, "any3": lambda d: d.niaps_frac3 > 0,
         "maj3": lambda d: d.niaps_frac3 >= 5 / 9}


def summarise(d):
    cand = d.traj_class.isin([1, 2, 3])
    out = {"candidates_kha": round(cand.sum() * HA / 1e3, 1)}
    for k, f in RULES.items():
        inv = cand & f(d)
        r = {"invaded_kha": round(inv.sum() * HA / 1e3, 1), "invaded_share": round(inv.sum() / cand.sum(), 4)}
        for lab, m in (("invaded", inv), ("not_flagged", cand & ~inv)):
            c = d.loc[m, "cls_bio_2022"].astype(str)
            c = c[c != "no_data"]
            r[lab] = c.value_counts(normalize=True).reindex(["good", "indistinguishable", "poor"], fill_value=0).round(4).to_dict()
        out[k] = r
    return out


def main():
    d = pm.load()
    fr = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                         columns=["pid", "niaps_frac3"])
    d = d.merge(fr, on="pid")
    d = d[~d.bioregion_id.isin(list(deploy.SKIP)) & d.sanlc_2022.isin([1, 2]) & d.traj_class.notna()]
    cand = d[d.traj_class.isin([1, 2, 3])]
    inv = cand[cand.niaps == 1].groupby("bioregion_id").size().sort_values(ascending=False)
    b = int(sys.argv[1]) if len(sys.argv) > 1 else int(inv.index[0])
    names = pd.read_csv(lib.HERE.parent / "national" / "data" / "summary_bioregion.csv")
    name = names.set_index("bioregion_id").iloc[:, 0].get(b, str(b)) if "bioregion_id" in names else str(b)
    out = {"bioregion_id": b, "bioregion": str(name), "test": summarise(d[d.bioregion_id == b]),
           "national": summarise(d)}
    (lib.HERE / "results" / "niaps_window_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
