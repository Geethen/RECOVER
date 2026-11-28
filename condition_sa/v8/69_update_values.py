"""Values the 6 Nov caveat-4 rerun did not recompute (2026-11-06, evening).

  1. positive-trend land with local references: area and class shares (Section 3.5); the class is the reported
     scope's (the pixel subset with a local ring is a coverage diagnostic and does not depend on the scope)
  2. NIAPS flag share of regeneration candidates by trajectory type (Section 3.2)
  3. the four caveat bioregions alone (Fig. S7, Section 3.5) as a check
Same population and class rule as 44_paper_figures.py (reported bioregions, SANLC 2022 1-2, reported class =
deploy.REPORT_SCOPE: bioregion since 2026-11-12 (user), before that the hybrid; V8_REPORT_SCOPE=hyb restores it).
Run: pixi run python v8/69_update_values.py  -> results/update_values_caveat4.json
"""
import importlib.util
import json

import numpy as np

import lib

_s = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)
HA = pf.pm.HA


def shares(s):
    s = s.astype(str)
    s = s[s.isin(pf.CLASSES)]
    return {"kha": round(len(s) * HA / 1e3, 1), **{k: round(100 * float((s == k).mean()), 1) for k in pf.CLASSES}}


def main():
    d = pf.load()
    p = d[d["pop"]]
    pos = p.group.isin(pf.POSITIVE)
    loc = p.cls_loc_2022.astype(object).notna() & (p.cls_loc_2022.astype(str) != "no_data")
    out = {"report_scope": pf.RS, "population_kha": round(len(p) * HA / 1e3, 1),
           "positive_trend": shares(p.loc[pos, "cls_rep_2022"]),
           "positive_trend_local": shares(p.loc[pos & loc, "cls_rep_2022"]),
           "positive_trend_local_share_pct": round(100 * float(loc[pos].mean()), 1),
           "scored_local_share_pct": round(100 * float(loc.mean()), 1)}
    cand = p[p.traj_class.isin([1, 2, 3])]
    out["niaps_share_by_traj_class"] = {str(pf.pm.GROUPS[int(c)]): round(100 * float((g.niaps == 1).mean()), 1)
                                        for c, g in cand.groupby("traj_class")}
    out["niaps_share_all_candidates"] = round(100 * float((cand.niaps == 1).mean()), 1)
    c = d[d["pop_caveat"]]
    out["caveat4_all"] = shares(c.cls_rep_2022)
    out["caveat4_positive_trend"] = shares(c.loc[c.group.isin(pf.POSITIVE), "cls_rep_2022"])
    (lib.HERE / "results" / "update_values_caveat4.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
