"""Which contrast pool gives the lowest sub-score, 2022.

Under the deployed combination no single pool "sets" the DoR, but the pool with the lowest sub-score
m_con / (m_ref + m_con) is the one the pixel most resembles, and it pulls the combined score down most. Shares of the
scored old-field area (reported bioregions, reported scope, pixels with a 2022 class) where each pool gives the lowest
sub-score, nationally and by biome; plus the mean gap between the DoR and the lowest sub-score.
Reuses numbers/ecology_summaries.py load() (setter = argmin of the available sub-scores).

Inputs: as numbers/ecology_summaries.py
Outputs: results/lowest_subscore.json
Run: pixi run python workflow/sensitivity/lowest_contrast_pool.py
"""
import json

import numpy as np

import paths
import shared

es = paths.load_script("numbers/ecology_summaries.py", "es")


def main():
    d = es.load()
    d = d[d.reported & (d.cls_rep_2022 != "no_data")]
    out = {"n_pixels": int(len(d)), "area_kha": round(len(d) * es.HA / 1e3, 1),
           "national": d.setter.value_counts(normalize=True).round(4).to_dict(), "by_biome": {}}
    for bm, x in d.groupby("biome"):
        out["by_biome"][bm] = {**x.setter.value_counts(normalize=True).round(4).to_dict(),
                               "area_kha": round(len(x) * es.HA / 1e3, 1)}
    # pixels with the invaded pool available: share where it is lowest
    has_inv = np.isfinite(d.m_niaps.to_numpy())
    out["where_invaded_pool_used"] = {"share_of_area": round(float(has_inv.mean()), 4),
                                      **d.loc[has_inv, "setter"].value_counts(normalize=True).round(4).to_dict()}
    (paths.RESULTS / "lowest_subscore.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
