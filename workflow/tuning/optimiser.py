"""Multi-objective Bayesian optimisation (BoTorch qLogNEHVI) of one tuning stage, plus the selection rule.

Runs in the separate optimiser environment (workflow/tuning/optenv: pytorch + botorch) and calls the evaluator of
the stage (stage1_bioregion.py or stage2_local.py) in the main environment as a subprocess, so the locked paper
environment is untouched. Every trial is appended to workflow/tuning/runs/<stage>/trials.jsonl (resumable):
parameters, objectives, held-back values, constraints, feasibility, hypervolume so far, Pareto flag.

Objectives are expressed as change from the deployed (starting) setting in units of a tolerance per objective;
the reference point is -1 on every axis (starting setting minus one tolerance), so the starting point alone has
hypervolume 1 and the hypervolume ratio (HV / 1) is the reported diagnostic. The first 16 trials are Sobol
draws; after that each batch of q trials maximises the noisy expected hypervolume improvement of a Gaussian
process per objective and constraint. Failed evaluations enter the model with the worst observed values.
Selection ("pick" mode): the rule is fixed before any result is read; see pick().
Inputs: the stage's evaluator script (STAGES below); for stage 2, --base = JSON with the stage-1 parameters.
Outputs: workflow/tuning/runs/<stage>/trials.jsonl, front.json, pick.json, pick_params.json.
Run: cd workflow/tuning/optenv && pixi run python ../optimiser.py stage1 --n 120 --q 2
     cd workflow/tuning/optenv && pixi run python ../optimiser.py pick stage1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import paths

import numpy as np
import torch
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from gpytorch.mlls import SumMarginalLogLikelihood
from torch.quasirandom import SobolEngine

torch.set_default_dtype(torch.float64)
BO = Path(__file__).resolve().parent
ROOT = BO.parents[1]                                   # repository root (pixi.toml)

# name: (low, high, log, integer); deployed value
STAGES = {
    "stage1": {
        "script": "workflow/tuning/stage1_bioregion.py",
        "space": {"k": (5, 100, True, True), "shrink": (0.01, 0.8, True, False), "cut": (0.005, 0.05, True, False),
                  "old_km": (0.0, 10.0, False, False), "agg_t": (0.0, 1.0, False, False),
                  "adj_km": (0.0, 30.0, False, False)},
        "deployed": {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "agg_t": 0.0, "adj_km": 10.0},
        "objectives": {"J": 0.01, "auc_tr": 0.01, "auc_inv": 0.02, "auc_adj": 0.01},   # name: tolerance (all max)
        "constraints": {"plots_scored": (">=", 0.99), "nat_scored_min": (">=", 0.95)},
    },
    # stage 2: local scores; the bioregion-scope parameters come from --base (the stage-1 pick)
    "stage2": {
        "script": "workflow/tuning/stage2_local.py",
        "space": {"k_local": (5, 100, True, True), "excl_km": (0.0, 10.0, False, False), "pad": (0.0, 1.0, False, False)},
        "deployed": {"k_local": 25, "excl_km": 3.0, "pad": 1.0},
        "objectives": {"local_share": 0.02, "neg_radius": 5.0, "decisive": 0.02, "neg_contam": 0.005, "J_hyb": 0.01},
        "constraints": {"auc_tr": ("rel>=", 0.01)},
    },
}


def to_unit(p, space):
    u = []
    for n, (lo, hi, lg, _) in space.items():
        v = float(p[n])
        u.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if lg else (v - lo) / (hi - lo))
    return np.clip(u, 0, 1)


def from_unit(u, space):
    p = {}
    for x, (n, (lo, hi, lg, it)) in zip(u, space.items()):
        v = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if lg else float(lo + x * (hi - lo))
        p[n] = int(round(v)) if it else round(v, 4)
    return p


def run_eval(cfg, p):
    t0 = time.time()
    r = subprocess.run(["pixi", "run", "--manifest-path", str(ROOT / "pixi.toml"), "python", cfg["script"],
                        json.dumps(p), *cfg.get("args", [])], cwd=ROOT, capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        return {"params": p, "error": (r.stderr or r.stdout)[-2000:], "seconds": round(time.time() - t0, 1)}
    return json.loads(line[0][7:])


def limit(cfg, n, base):
    """Absolute limit of constraint n; "rel>=" limits are trial 0's value minus the tolerance."""
    op, v = cfg["constraints"][n]
    return (">=", base["constraints"][n] - v) if op == "rel>=" else (op, v)


def feasible(cfg, res, base=None):
    if "error" in res:
        return False
    base = base or res
    for n in cfg["constraints"]:
        op, v = limit(cfg, n, base)
        x = res["constraints"].get(n)
        if x is None or not np.isfinite(x) or (op == ">=" and x < v) or (op == "<=" and x > v):
            return False
    return all(np.isfinite(res["objectives"][o]) for o in cfg["objectives"])


def scaled(cfg, res, base):
    return [(res["objectives"][o] - base[o]) / tol for o, tol in cfg["objectives"].items()]


def hv_and_front(Y):
    """Y (n, m) scaled objectives of feasible trials; reference point -1."""
    if len(Y) == 0:
        return 0.0, np.zeros(0, bool)
    T = torch.tensor(Y)
    nd = is_non_dominated(T)
    ref = -torch.ones(T.shape[1])
    keep = nd & (T > ref).all(-1)
    hv = Hypervolume(ref).compute(T[keep]) if keep.any() else 0.0
    return float(hv), nd.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--n_init", type=int, default=16)
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--base", default=None, help="stage 2: JSON file with the stage-1 parameters")
    ap.add_argument("--replay", default=None, help="trials.jsonl of an earlier run: re-evaluate its parameters first")
    a = ap.parse_args()
    cfg = dict(STAGES[a.stage])
    if a.base:
        cfg["args"] = ["--base", str(Path(a.base).resolve())]
    space = cfg["space"]
    out = paths.TUNING / a.stage
    out.mkdir(parents=True, exist_ok=True)
    log = out / "trials.jsonl"
    T = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    def record(res, source):
        res["trial"] = len(T)
        res["source"] = source
        res["feasible"] = feasible(cfg, res, T[0] if T else None)
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        base = T[0]["objectives"] if T else res["objectives"]
        res["scaled"] = scaled(cfg, res, base) if res["feasible"] else None
        T.append(res)
        F = [t for t in T if t["feasible"]]
        hv, nd = hv_and_front(np.array([t["scaled"] for t in F]))
        for t, f in zip(F, nd):
            t["pareto"] = bool(f)
        res["hv"] = hv
        with log.open("a") as fh:
            fh.write(json.dumps(res, default=float) + "\n")
        (out / "front.json").write_text(json.dumps([t["trial"] for t in F if t.get("pareto")]))
        print(f"trial {res['trial']:3d} {source:7s} feas {res['feasible']!s:5s} "
              f"{json.dumps(res.get('objectives', {}), default=lambda x: round(x, 4))} HV {hv:.3f} "
              f"({res['seconds']} s)", flush=True)

    if not T:                                           # trial 0 = the starting setting (the baseline of the scaling)
        record(run_eval(cfg, cfg["deployed"]), "deployed")
    if a.replay:                                        # re-evaluate an earlier run's trials in order
        old = [json.loads(x) for x in Path(a.replay).read_text().splitlines() if x.strip()]
        todo = [t for t in old[len(T):] if t["source"] != "deployed"]
        for i in range(0, len(todo), a.q):
            chunk = todo[i:i + a.q]
            with ThreadPoolExecutor(a.q) as ex:
                for t, res in zip(chunk, ex.map(lambda t: run_eval(cfg, {n: t["params"][n] for n in space}), chunk)):
                    record(res, t["source"])
    sob = SobolEngine(len(space), scramble=True, seed=1108)
    sob.fast_forward(max(0, min(len(T), a.n_init) - 1))
    while len(T) < a.n:
        n_feas = sum(t["feasible"] for t in T)
        if len(T) < a.n_init or n_feas < 4:
            U = sob.draw(a.q).numpy()
            src = "sobol"
        else:
            U = propose(cfg, T, a.q)
            src = "qlognehvi"
        with ThreadPoolExecutor(a.q) as ex:
            for res in ex.map(lambda u: run_eval(cfg, from_unit(u, space)), U):
                record(res, src)


def propose(cfg, T, q):
    space = cfg["space"]
    X = torch.tensor(np.array([to_unit(t["params"], space) for t in T]))
    base = T[0]["objectives"]
    obj_names = list(cfg["objectives"])
    cons = [(n, limit(cfg, n, T[0])) for n in cfg["constraints"]]
    ys = []
    for t in T:                                         # failed runs: worst observed values (pushes away)
        if "error" in t or any(not np.isfinite(t["objectives"].get(o, np.nan)) for o in obj_names):
            ys.append([np.nan] * (len(obj_names) + len(cons)))
            continue
        c = [(t["constraints"][n] - v) if op == ">=" else (v - t["constraints"][n]) for n, (op, v) in cons]
        ys.append(scaled(cfg, t, base) + c)
    Y = np.array(ys, float)
    for j in range(Y.shape[1]):
        col = Y[:, j]
        col[~np.isfinite(col)] = np.nanmin(col) - 1.0 if np.isfinite(col).any() else -1.0
    Y = torch.tensor(Y)
    models = [SingleTaskGP(X, Y[:, [j]], input_transform=Normalize(X.shape[1]), outcome_transform=Standardize(1))
              for j in range(Y.shape[1])]
    model = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    m = len(obj_names)
    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model, ref_point=[-1.0] * m, X_baseline=X, prune_baseline=True,
        objective=IdentityMCMultiOutputObjective(outcomes=list(range(m))), constraints=[(lambda Z, j=j: -Z[..., m + j]) for j in range(len(cons))])
    U, _ = optimize_acqf(acq, bounds=torch.stack([torch.zeros(X.shape[1]), torch.ones(X.shape[1])]), q=q,
                         num_restarts=10, raw_samples=512, sequential=True)
    return U.numpy()


def pick(stage):
    """Selection rule fixed before any result was read: among feasible Pareto trials whose
    held-back value of every objective is no more than one tolerance below the deployed trial's held-back value,
    take the largest sum of scaled search-set improvements (tolerance units). Writes runs/<stage>/pick.json."""
    cfg = STAGES[stage]
    out = paths.TUNING / stage
    T = [json.loads(x) for x in (out / "trials.jsonl").read_text().splitlines()]
    front = set(json.loads((out / "front.json").read_text()))
    h0 = T[0].get("holdout") or {}
    ok = []
    for t in T:
        if not t["feasible"] or t["trial"] not in front:
            continue
        h = t.get("holdout") or {}
        if all(o not in h0 or h.get(o) is None or h[o] >= h0[o] - tol for o, tol in cfg["objectives"].items()):
            ok.append((sum(t["scaled"]), t))
    best = max(ok, key=lambda x: x[0])[1] if ok else T[0]
    res = {"trial": best["trial"], "params": best["params"], "objectives": best["objectives"],
           "holdout": best.get("holdout"), "score": sum(best["scaled"]) if best.get("scaled") else 0.0,
           "n_candidates": len(ok), "rule": pick.__doc__}
    (out / "pick.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "pick_params.json").write_text(json.dumps(best["params"]))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1:2] == ["pick"]:
        pick(sys.argv[2])
    else:
        sys.exit(main())
