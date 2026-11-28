"""Would EFG units help instead of bioregions? (user, 2026-10-25)

Only the thicket EFGs (Arid / Mesic / Valley; SBAPP vegtype_efg.csv, 18 VegMap L5 types) are mapped, so the
test is in Albany Thicket, where the expert labels are. Sample sizes (2022, reference rule of deploy.py) decide
what can be swapped:
  pools per EFG   reference = stable naturals > 3 km from old fields; converted; core NIAPS, all of that EFG
                  (any bioregion). Needs >= 25 of each; checked and reported per EFG.
  variants        B    deployed bioregion-20 model (deploy.build)
                  E_ref  reference pool of the probe's EFG; converted, adjacent and NIAPS pools as B
                         (an EFG with < 25 references keeps B)
                  E_all  E_ref + converted and NIAPS pools of the EFG where >= 25 (else B's pool)
                  B_size control: B with its reference pool thinned at random to E_ref's size (fewer references
                         vs EFG restriction)
Metric: thicket class ranking M (mean of the three class-pair AUCs, mean over EFGs; 20_autoresearch.Evaluator)
on the expert test points and on the 2,353 SBAPP training plots, 2022 and 2025; paired 10 km-cell bootstrap of
M(variant) - M(B) on the test points.
Output: results/efg_units.json. Run: pixi run python v8/59_efg_units.py
"""
import copy
import importlib.util
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import deploy
import lib
from lib import EMB

_s = importlib.util.spec_from_file_location("a1", lib.HERE / "20_autoresearch.py")
a1 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(a1)
B, YEARS = 20, (2022, 2025)
EFG = pd.read_csv(lib.HERE.parents[3] / "SBAPP_Stephni" / "psu_area_share" / "data" / "vegtype_efg.csv")
EFG_OF = dict(zip(EFG.vegtype, EFG.efg))


def main():
    V = pd.read_parquet(lib.HERE / "data" / "vegtype_v3.parquet")
    T = pd.read_parquet(lib.HERE / "data" / "test_points.parquet")[["pid", "consensus", "efg", "x", "y"]].assign(set="test")
    P = pd.read_parquet(lib.HERE / "data" / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
    P = P[P["set"] == "plot"].rename(columns={"cls": "consensus"}).assign(set="train")
    probes = pd.concat([T, P], ignore_index=True)
    res = {}
    for y in YEARS:
        N = deploy.national(y)
        N["efg"] = N.pid.map(dict(zip(V.pid, V.vt))).map(EFG_OF)      # assignment keeps N.attrs["adj"]
        m = deploy.build(N, B, y, oth_u=deploy.unit_rows(N[EMB].to_numpy(np.float32)))
        crop = N.cultivated_test.astype(bool) & (N.role == "bad")
        cut = N[crop].groupby("bioregion_id").iav.quantile(deploy.CUT)
        st = (N.role == "good") & (N.iav <= N.bioregion_id.map(cut)) & deploy.ref_rule(N)
        Z = m.whiten(N[EMB].to_numpy(np.float32))
        xy = N[["x", "y"]].to_numpy()
        pool = lambda s: (np.ascontiguousarray(Z[s.to_numpy()], np.float32), xy[s.to_numpy()],
                          cKDTree(xy[s.to_numpy()]))
        sizes, models = {}, {"B": {}, "E_ref": {}, "E_all": {}, "B_size": {}}
        rng = np.random.default_rng([lib.SEED, y])
        b_ref = np.flatnonzero(((N.bioregion_id == B) & st).to_numpy())
        for g in sorted(EFG.efg.unique()):
            ing = N.efg == g
            n = {"stable_ref": int((ing & st).sum()), "converted": int((ing & (N.role == "bad")).sum()),
                 "cropland": int((ing & crop).sum()), "niaps_core": int((ing & (N.niaps_frac3 > 1 - 1e-6)).sum())}
            sizes[g] = n
            models["B"][g] = m
            mr = copy.copy(m)
            mr.pools = dict(m.pools)
            if n["stable_ref"] >= deploy.K:
                mr.pools["good"] = pool(ing & st)
            models["E_ref"][g] = mr
            ma = copy.copy(mr)
            ma.pools = dict(mr.pools)
            if n["converted"] >= deploy.K:
                ma.pools["conv"] = pool(ing & (N.role == "bad"))
            if n["niaps_core"] >= deploy.K:
                ma.pools["niaps"] = pool(ing & (N.niaps_frac3 > 1 - 1e-6))
            models["E_all"][g] = ma
            mb = copy.copy(m)                   # control: bioregion references, thinned to the EFG pool's size
            mb.pools = dict(m.pools)
            if n["stable_ref"] >= deploy.K:
                pick = np.zeros(len(N), bool)
                pick[rng.choice(b_ref, min(n["stable_ref"], len(b_ref)), replace=False)] = True
                mb.pools["good"] = pool(pd.Series(pick))
            models["B_size"][g] = mb
        E = pd.read_parquet(lib.HERE / "data" / f"emb_{y}.parquet")
        q = probes.merge(E, on="pid", how="inner").reset_index(drop=True)
        X, qxy = q[EMB].to_numpy(np.float32), q[["x", "y"]].to_numpy()
        S = {}
        for v, ms in models.items():
            s = np.full(len(q), np.nan, np.float32)
            for g, mm in ms.items():
                i = np.flatnonzero(q.efg.to_numpy() == g)
                if len(i):
                    s[i] = deploy.score(mm, X[i], qxy[i])
            S[v] = s
        out = {"pool_sizes": sizes, "swapped": {
            "E_ref": [g for g, n in sizes.items() if n["stable_ref"] >= deploy.K],
            "E_all_conv": [g for g, n in sizes.items() if n["converted"] >= deploy.K],
            "E_all_niaps": [g for g, n in sizes.items() if n["niaps_core"] >= deploy.K]}}
        for st_ in ("test", "train"):
            k = (q["set"] == st_).to_numpy() & q.consensus.isin(lib.CLS).to_numpy()
            ev = a1.Evaluator(q.consensus.to_numpy()[k], q.efg.to_numpy()[k])
            out[st_] = {v: {"M": round(float(ev.J(s[k])), 4),
                            **{t: round(float(np.nanmean([ev.table(s[k])[(t, p)] for p in a1.PAIRS])), 4)
                               for t in a1.TYPES}} for v, s in S.items()}
        k = (q["set"] == "test").to_numpy() & q.consensus.isin(lib.CLS).to_numpy()
        out["test_diff_vs_B"] = {v: a1.paired_boot(q.consensus.to_numpy()[k], q.efg.to_numpy()[k], qxy[k],
                                                   S[v][k], S["B"][k]) for v in ("E_ref", "E_all", "B_size")}
        res[str(y)] = out
        print(y, json.dumps({kk: out[kk] for kk in ("pool_sizes", "swapped", "test", "train")}), flush=True)
    (lib.HERE / "results" / "efg_units.json").write_text(json.dumps(res, indent=1, default=float))
    for y in res:
        print(y, {v: d["all"] for v, d in res[y]["test_diff_vs_B"].items()})


if __name__ == "__main__":
    main()
