"""NESTED run with a FIFTH objective, the decisive share (user, 2026-11-21; Methods v2 thread 5bff3053).
Fixed before the run (written 2026-11-21, before any nested_dec result):
  * Identical to the criterion-1 run runs/nested_crit1 (nested_driver_inv.py with NESTED_OUT=runs/nested_crit1,
    `run --fast --parallel`): same ranges (SPACE), shared design (pre-optimisation setting + the same 16 Sobol
    points, seed 1109), 48 qLogNEHVI trials per fold with q 2, mc32 + alpha 1e-4, the same torch seeds, the
    same four objectives and floors, the same coverage constraints, no_inv_ref, the same snapping. The data
    are those of nested_crit1 (national_points_v3 after the criterion-1 fix; all 31 bioregions of
    stage1_eval.REGIONS, so West Coast Renosterveld, later skipped from the reported maps, is still in).
  * Evaluator nested_eval_dec.py = nested_eval_fast.py + the decisive share (test_nested_dec.py: the four old
    objectives are bit-identical at the deployed and the pre-optimisation settings).
  * Fifth objective "dec": per bioregion, the share of query points whose DoR 95% bootstrap interval lies
    clear of the class threshold (lo > thr or hi < thr; i.e. not indeterminate), out of fold; query points =
    up to 150 held-out untransformed natural probes + up to 150 old-field sample points per bioregion;
    per-point intervals (not pooled per 1 km cell as in the maps), B = 100 draws of every pool; threshold =
    out-of-fold Youden between held-out stable naturals and held-out converted points (details in
    nested_eval_dec.py). Objective = median over the inner bioregions, maximised (higher = more decisive).
  * Floor for dec: 0.80, a stated minimum just below the pre-optimisation setting, whose inner values are
    0.818-0.843 over the five folds (all-data 0.832). Noise check before the run (dec_noise_check.py,
    runs/nested_dec_pre/noise.json): at the deployed setting (k 35) five bootstrap seeds gave all-data
    0.858-0.865 (SD about 0.003) and inner values within about 0.01 per fold.
  * Hypervolume reference point = the five floors (as before).
  * Selection rule (primary, unchanged from nested_crit1): among inner-feasible settings meeting all FIVE
    floors, those within 0.005 of the highest inner invaded AUC; of these, the smallest mean of the median inner
    d_good and d_bad; then snap to the grid and keep the snapped point if it is still feasible. The decisive
    share therefore acts through the search (Pareto front) and its floor, not in the tie-break.
  * Secondary rule (reported alongside, not used for the deployed setting unless the user decides so): the same
    set within 0.005 of the highest inner invaded AUC, then the HIGHEST inner decisive share (rounded to 3
    decimals; ties -> smallest mean distance); snapped and checked the same way (source "snapped_dec").
  * The all-data selection applies each rule to every configuration of the run on all 31 bioregions
    (nested_dec_pick.py), as nested_inv_pick.py did.
Output: runs/nested_dec/. Run (optenv): env NESTED_OUT unset; pixi run python ../nested_driver_dec.py run --fast --parallel

nested_driver_inv.py description follows.
NESTED run with the invaded-reference rule (user, 2026-11-10): identical to nested_driver_final.py (spec,
ranges, objectives, floors, constraints, shared design = pre-optimisation settings + the same 16 Sobol points,
selection rule, snapping, mc32 + alpha 1e-4) except that every evaluated configuration carries
"no_inv_ref": true, i.e. mapped invaded points (NIAPS niaps_frac3 > 0) are never reference points
(nested_eval_fast.py; checked by test_no_inv_ref.py). The old-field buffer (old_km, 0-6 km) and the stability cut
(0.005-0.05) stay searched parameters. Fixed before the run. Output: runs/nested_inv/.

nested_driver_final.py description follows.
FINAL nested run (user, 2026-11-10): the single nested cross-validation that gives the reported performance
estimate and, by the same rule on all data, the deployed settings. Specification fixed before the run:
  * Objectives as v2: TWCV-weighted J (plots, k-NNDM plot folds), TWCV-weighted transformed and invaded AUC
    (bioregion k-NNDM folds); adjacent AUC unweighted (its probes lie outside the bioregion). Floors unchanged.
  * Ranges: stable cut 0.005-0.05 (log, as v1), old-field buffer 0-6 km, others as v1/v2.
  * Constraints: coverage only (plots_scored >= 0.99, nat_scored_min >= 0.95); no threshold-shift constraint.
  * Shared design: the deployed settings (chosen before any optimisation) + 16 Sobol points. Nothing from
    earlier runs (no configuration A, no v1 pick, no old-field profile), so no outer data enter any fold.
  * Neighbour distances (nested_eval_fast.geo_knn_km): per bioregion, the median over natural probes of the
    median geographic distance to the k references the score uses, for the near-natural pool (d_good) and
    for the converted + adjacent + NIAPS pools together (d_bad). Smaller (more local) is preferred.
  * Selection rule: among inner-feasible settings meeting all floors, those within 0.005 of the highest inner
    invaded AUC; of these, the smallest mean of the median inner d_good and d_bad; then snap to the grid and
    keep the snapped point if it is still feasible. The deployed settings = the same rule on all data.
Output: runs/nested_final/.

v2 description follows.
SECOND nested run (v2, user 2026-11-09 evening). Same design as nested_driver.py (v1, runs/nested) except:
  * TWCV weighting: J is the TWCV-weighted plot J (Jw_*, plot_twcv_weights.py) and the invaded AUC is the
    TWCV-weighted invaded AUC (auc_inv_w, the bioregion k-NNDM fold weights). The transformed AUC was already
    weighted; the adjacent AUC stays unweighted (its probes lie outside the target bioregion).
  * The threshold-shift constraint (median |threshold 3 km - 5 km| <= 0.01) is dropped; the evaluator skips it.
  * Wider ranges: stable cut 0.005-0.25 (log; was 0.005-0.05), old-field buffer 0-6 km (was 0-4.5).
  * old_km = 0 means "no buffer": the old fields themselves are never references (they are the unlabelled
    sample; no near-natural point lies on an old field, 0.01% are within 10 m), so 0 = old fields left out only.
  * Extra shared design points: an old-field buffer profile (v1 full-data pick with old_km 0-6 km).
  * Faster proposals: qLogNEHVI with 32 QMC samples (was 128) and box-decomposition alpha 1e-4 (was exact).
    Benchmark at 66 points, 6 outputs, 2 threads (2026-11-10): default 2549 s, mc32 1359 s, alpha 1e-4 1746 s,
    and the same exact criterion at the proposals (log NEHVI -14.45 / -14.38 / -14.37); mc32 + alpha 1e-4 was
    the fastest at equal criterion in a second run. ParEGO took 18 s but its proposals scored far lower (-18.5);
    a batched multi-output GP did not help (2485 s). Torch seeded per fold and trial.
Output: runs/nested_v2/. v1 is unchanged.

v1 description follows.
Nested (5 outer folds) multi-objective Bayesian optimisation of the v8 bioregion-scope score (user, 2026-11-09).

Outer fold i holds out a group of about 6 bioregions (nested_split.json, stratified by biome and NIAPS test)
and a pair of knndm plot folds. Inside fold i the search sees only the inner bioregions (median AUCs) and the
inner 8 plot folds (J). Shared, data-independent design points (deployed, configuration A, 16 Sobol points)
are evaluated once; the 48 acquisition trials of each fold are its own (no fold sees another fold's search).

Objectives (maximised, raw AUC units): J, auc_tr, auc_inv, auc_adj. Hypervolume reference point = the
acceptability floors FLOORS. (A per-axis weight would not change hypervolume rankings - hypervolume scales by
the weight - so the preference for invaded separation is in the selection rule, not in the hypervolume.)
Constraints: plots scored >= 0.99, natural probes scored >= 0.95 in every inner bioregion, median over inner
bioregions of |threshold shift 3 vs 5 km| <= 0.01 (contamination fix; exclusion fixed at 3 km). First version
used the max over bioregions: per-bioregion Youden shifts are noisy (signed mean ~0, median 0.003, max up to
0.03-0.05 even at deployed), so no configuration was feasible; changed after 4 fold-0 trials, which were
discarded (runs/nested/fold0_maxshift_discarded.jsonl), 2026-11-09.
Selection rule (pre-stated 2026-11-09, before any nested result): among inner-feasible trials meeting every
floor, take the highest inner invaded AUC; among trials within 0.005 of it prefer the smallest agg_t, then
old_km closest to 3 km; snap to the grid (k integer, km 0.25, shrink 0.025, cut 0.005, agg_t 0.1), evaluate the
snapped configuration and keep it if it still meets the floors and constraints on the inner set, else keep the
unsnapped one. Only then are the outer values read.
Run (optenv): pixi run python ../nested_driver.py run [--n_acq 48 --q 2];  ... report
Speed options (2026-11-09; with the defaults the search uses the original settings - not the identical
trajectory, since the proposal optimiser was never seeded):
  --fast            persistent workers running nested_eval_fast.py (same values as nested_eval.py to float32
                    rounding, about 5x less work per configuration, no start-up per trial); --eval_threads n
                    caps each worker's numba/BLAS threads
  --parallel        the outer folds as concurrent processes (each logs to runs/nested/fold<i>.log); the folds
                    share only the design points, so this changes nothing but the wall time. Each fold takes
                    runs/nested/fold<i>.lock; stop the original (lock-free) driver first
  --mc/--restarts/--raw/--alpha   qLogNEHVI MC samples (128), optimiser restarts (10) and raw samples (512),
                    box-decomposition alpha (0 = exact). Lower values make each proposal faster but change the
                    search, so they must be the same for all folds
  --torch_threads n torch threads of each driver process
  fold --fold i     run one fold only (used by --parallel)
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from gpytorch.mlls import SumMarginalLogLikelihood
from torch.quasirandom import SobolEngine

import bo_driver as bd

torch.set_default_dtype(torch.float64)
OUT = Path(os.environ.get("NESTED_OUT", bd.BO / "runs" / "nested_dec"))   # NESTED_OUT: test runs only
SPACE = {"k": (5, 100, True, True), "shrink": (0.01, 0.8, True, False), "cut": (0.005, 0.05, True, False),
         "old_km": (0.0, 6.0, False, False), "agg_t": (0.0, 1.0, False, False), "adj_km": (0.0, 40.0, False, False)}
CFG = {"script": "v8/bo/nested_eval.py"}
FAST = os.environ.get("NESTED_EVAL_SCRIPT", "v8/bo/nested_eval_dec.py")       # override: test runs only
DEC_FLOOR = 0.80          # stated before the run, see the docstring
OBJ = ["J", "auc_tr", "auc_inv", "auc_adj", "dec"]
FLOORS = {"J": 0.70, "auc_tr": 0.93, "auc_inv": 0.60, "auc_adj": 0.90, "dec": DEC_FLOOR}
DEPLOYED = {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "agg_t": 0.0, "adj_km": 10.0}
CONFIG_A = {"k": 15, "shrink": 0.05, "cut": 0.05, "old_km": 3.75, "agg_t": 0.0, "adj_km": 30.0}
PICK_V1 = {"k": 13, "shrink": 0.2, "cut": 0.05, "old_km": 4.0, "agg_t": 0.8, "adj_km": 27.25}   # v1 full-data rule pick
OLD_PROFILE = [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]       # PICK_V1 with these buffers (4 km = PICK_V1 itself)
N_SHARED = 1 + 16
THR_MAX = 0.01


def split():
    return json.loads((bd.BO / "nested_split.json").read_text())


def part_values(res, regions, pairs_idx, part):
    """Objectives and constraint values of `res` on a set of bioregions; J on inner/outer plots of fold pairs_idx."""
    R = [r for r in res["regions"] if r["bioregion"] in regions]
    med = lambda c: float(np.median([r[c] for r in R if r.get(c) is not None])) if any(r.get(c) is not None for r in R) else float("nan")  # noqa: E731
    pj = res["plots"]
    v = {"J": float(np.mean([pj[f"Jw_{part}_{pairs_idx}_{y}"] for y in (2022, 2025)])),
         "auc_tr": med("auc_tr"), "auc_inv": med("auc_inv_w"), "auc_adj": med("auc_adj"), "dec": med("dec"),
         "dec_nat": med("dec_nat"), "dec_old": med("dec_old"), "half_med": med("half_med"),
         "J_unw": float(np.mean([pj[f"J_{part}_{pairs_idx}_{y}"] for y in (2022, 2025)])), "auc_inv_unw": med("auc_inv"),
         "d_good": med("d_good_km"), "d_bad": med("d_bad_km")}
    v["d_mean"] = 0.5 * (v["d_good"] + v["d_bad"])
    c = {"plots_scored": min(pj["plots_scored_2022"], pj["plots_scored_2025"]),
         "nat_scored_min": min(r["nat_scored"] for r in R)}
    return v, c


def ok_cons(c):
    return c["plots_scored"] >= 0.99 and c["nat_scored_min"] >= 0.95


def meets_floors(v):
    return all(np.isfinite(v[o]) and v[o] >= FLOORS[o] for o in OBJ)


def inner_of(res, i, sp):
    regs = set(b for j, g in enumerate(sp["bioregion_groups"]) if j != i for b in g)
    return part_values(res, regs, i, "inner")


def outer_of(res, i, sp):
    return part_values(res, set(sp["bioregion_groups"][i]), i, "outer")


def load(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def append(f, res):
    with f.open("a") as fh:
        fh.write(json.dumps(res, default=float) + "\n")


def run_eval_as_is(p):
    """bo_driver.run_eval with `pixi run --as-is`: with --parallel, many concurrent `pixi run` calls otherwise
    re-check the editable knndm install of the main environment and can race (seen in testing, 2026-11-09)."""
    t0 = time.time()
    r = subprocess.run(["pixi", "run", "--as-is", "--manifest-path", str(bd.ROOT / "pixi.toml"), "python", CFG["script"],
                        json.dumps({**p, "no_inv_ref": True})], cwd=bd.ROOT, capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        return {"params": p, "error": (r.stderr or r.stdout)[-2000:], "seconds": round(time.time() - t0, 1)}
    return json.loads(line[0][7:])


class WorkerDown(RuntimeError):
    pass


class Worker:
    """A persistent nested_eval_fast.py --serve process (main environment): one JSON line in, one RESULT out.
    A reader thread puts stdout lines on a queue so that start-up and evaluation have deadlines; a worker that
    dies or stalls is killed with its whole process tree (pixi launches python as a child)."""

    START_S, EVAL_S = 900, 1800

    def __init__(self, name, threads=0):
        self.name, self.threads, self.p, self.err = name, threads, None, None
        self.start()

    def start(self):
        env = dict(os.environ)
        if self.threads:
            for v in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env[v] = str(self.threads)
        OUT.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            self.err = open(OUT / f"worker_{self.name}.err", "a")
            # --as-is: concurrent `pixi run` calls otherwise re-check the editable knndm install and can race
            self.p = subprocess.Popen(["pixi", "run", "--as-is", "--manifest-path", str(bd.ROOT / "pixi.toml"), "python",
                                       FAST, "--serve"], cwd=bd.ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self.err, text=True, bufsize=1, env=env)
            self.q = queue.Queue()
            threading.Thread(target=self._read, args=(self.p.stdout, self.q), daemon=True).start()
            try:
                self.line("READY", self.START_S)
                return
            except WorkerDown:
                self.kill()
                if attempt == 2:
                    raise
                time.sleep(5)

    @staticmethod
    def _read(f, q):
        for x in f:
            q.put(x)
        q.put(None)                                     # EOF

    def line(self, tag, timeout):
        end = time.time() + timeout
        while True:
            try:
                x = self.q.get(timeout=max(1.0, end - time.time()))
            except queue.Empty:
                raise WorkerDown(f"worker {self.name}: no {tag.strip()} within {timeout} s (see {self.err.name})")
            if x is None:
                raise WorkerDown(f"worker {self.name} exited (see {self.err.name})")
            if x.startswith(tag):
                return x

    def __call__(self, params):
        """Result of one configuration; a crashed or stalled worker is restarted and the SAME configuration is
        retried once, so an infrastructure failure is not recorded as an observation. Raises if both fail."""
        for attempt in range(2):
            try:
                self.p.stdin.write(json.dumps({**params, "thr": False, "no_inv_ref": True}) + "\n")
                self.p.stdin.flush()
                res = json.loads(self.line("RESULT ", self.EVAL_S)[7:])
                res["evaluator"] = "fast"
                return res                              # an "error" here is the evaluator's own exception
            except (WorkerDown, OSError) as e:
                print(f"{e}; restarting (attempt {attempt + 1})", flush=True)
                self.kill()
                if attempt == 1:
                    raise
                self.start()

    def kill(self):
        if self.p is not None and self.p.poll() is None:
            if os.name == "nt":                         # pixi.exe -> python.exe: kill the tree
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.p.pid)], capture_output=True)
            else:
                self.p.kill()
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                pass
        if self.err is not None and not self.err.closed:
            self.err.close()

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.close()
            self.p.wait(60)
        except Exception:
            pass
        self.kill()


class Evaluator:
    """q configurations at a time: a subprocess per trial (nested_eval.py, as before) or q persistent fast workers."""

    def __init__(self, q, fast=False, threads=0, tag="0", as_is=False):
        self.q, self.fast, self.threads, self.tag, self.workers, self.as_is = q, fast, threads, tag, [], as_is

    def _start_workers(self):
        with ThreadPoolExecutor(self.q) as ex:          # start-up (national samples) in parallel
            futs = [ex.submit(Worker, f"{self.tag}_{j}", self.threads) for j in range(self.q)]
        errs = []
        for f in futs:                                  # keep every worker that started, so close() reaps it
            try:
                self.workers.append(f.result())
            except Exception as e:
                errs.append(e)
        if errs:
            self.close()
            raise errs[0]

    def __call__(self, P):
        if not self.fast:
            with ThreadPoolExecutor(self.q) as ex:
                return list(ex.map(lambda p: bd.run_eval(CFG, p), P) if not self.as_is else ex.map(run_eval_as_is, P))
        if not self.workers:                            # started on first use (a finished fold starts none)
            self._start_workers()
        out = []
        for s in range(0, len(P), self.q):
            chunk = P[s:s + self.q]
            with ThreadPoolExecutor(len(chunk)) as ex:
                out += list(ex.map(lambda w, p: w(p), self.workers[:len(chunk)], chunk))
        return out

    def close(self):
        for w in self.workers:
            w.close()
        self.workers = []


def propose(T, i, sp, q, mc=128, restarts=10, raw=512, alpha=0.0, seed=None):
    X = torch.tensor(np.array([bd.to_unit(t["params"], SPACE) for t in T]))
    ys = []
    for t in T:
        if "error" in t:
            ys.append([np.nan] * (len(OBJ) + 2))
            continue
        v, c = inner_of(t, i, sp)
        ys.append([v[o] - FLOORS[o] for o in OBJ] + [c["plots_scored"] - 0.99, c["nat_scored_min"] - 0.95])
    Y = np.array(ys, float)
    for j in range(Y.shape[1]):
        col = Y[:, j]
        col[~np.isfinite(col)] = np.nanmin(col) - 0.05 if np.isfinite(col).any() else -1.0
    Y = torch.tensor(Y)
    if seed is not None:
        torch.manual_seed(seed)
    model = ModelListGP(*[SingleTaskGP(X, Y[:, [j]], input_transform=Normalize(X.shape[1]),
                                       outcome_transform=Standardize(1)) for j in range(Y.shape[1])])
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    m = len(OBJ)
    extra = {} if mc == 128 else {"sampler": SobolQMCNormalSampler(sample_shape=torch.Size([mc]))}
    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model, ref_point=[0.0] * m, X_baseline=X, prune_baseline=True,
        objective=IdentityMCMultiOutputObjective(outcomes=list(range(m))),
        constraints=[(lambda Z, j=j: -Z[..., m + j]) for j in range(2)], alpha=alpha, **extra)
    U, _ = optimize_acqf(acq, bounds=torch.stack([torch.zeros(X.shape[1]), torch.ones(X.shape[1])]), q=q,
                         num_restarts=restarts, raw_samples=raw, sequential=True)
    return U.numpy()


def hv_inner(T, i, sp):
    Y = []
    for t in T:
        if "error" in t:
            continue
        v, c = inner_of(t, i, sp)
        if ok_cons(c) and meets_floors(v):
            Y.append([v[o] - FLOORS[o] for o in OBJ])
    if not Y:
        return 0.0
    Yt = torch.tensor(Y)
    return float(Hypervolume(torch.zeros(len(OBJ))).compute(Yt[is_non_dominated(Yt)]))


def snap(p):
    s = dict(p)
    s["k"] = int(round(p["k"]))
    s["old_km"] = round(round(p["old_km"] * 4) / 4, 2)
    s["adj_km"] = round(round(p["adj_km"] * 4) / 4, 2)
    s["shrink"] = max(0.025, round(round(p["shrink"] * 40) / 40, 3))
    s["cut"] = max(0.005, round(round(p["cut"] * 200) / 200, 3))
    s["agg_t"] = round(round(p["agg_t"] * 10) / 10, 1)
    return s


def select(T, i, sp, rule="inv"):
    """rule "inv" (primary, unchanged): within 0.005 of the best inner invaded AUC -> smallest d_mean.
    rule "dec" (secondary, reported only): within 0.005 of the best inner invaded AUC -> highest inner decisive
    share, ties (equal to 3 decimals) -> smallest d_mean."""
    cand = []
    for t in T:
        if "error" in t:
            continue
        v, c = inner_of(t, i, sp)
        if ok_cons(c) and meets_floors(v):
            cand.append((v["auc_inv"], t))
    if not cand:
        return None
    best = max(x[0] for x in cand)
    near = [t for a, t in cand if a >= best - 0.005]
    dkey = lambda t: (lambda d: d if np.isfinite(d) else np.inf)(inner_of(t, i, sp)[0]["d_mean"])  # noqa: E731
    if rule == "dec":
        near.sort(key=lambda t: (-round(inner_of(t, i, sp)[0]["dec"], 3), dkey(t), t["params"]["agg_t"],
                                 abs(t["params"]["old_km"] - 3.0)))
    else:
        near.sort(key=lambda t: (dkey(t), t["params"]["agg_t"], abs(t["params"]["old_km"] - 3.0)))
    return near[0]


def shared_stage(a, ev):
    shf = OUT / "shared.jsonl"
    S = load(shf)
    keys = list(SPACE)
    sob = SobolEngine(len(SPACE), scramble=True, seed=1109)
    design = [("deployed", DEPLOYED)] + [("sobol", bd.from_unit(u, SPACE)) for u in sob.draw(16).numpy()]
    todo = design[len(S):]
    for j in range(0, len(todo), a.q):
        chunk = todo[j:j + a.q]
        for (src, p), res in zip(chunk, ev([{k: p[k] for k in keys} for _, p in chunk])):
            res["source"] = src
            append(shf, res)
            print(f"shared {src:8s} {res.get('seconds')} s {'ERROR' if 'error' in res else ''}", flush=True)
    return load(shf)


def run_fold(i, a, ev, S, sp):
    ff = OUT / f"fold{i}.jsonl"
    F = load(ff)
    n_acq = sum(t.get("source") == "qlognehvi" for t in F)
    while n_acq < a.n_acq:
        t0 = time.time()
        U = propose(S + [t for t in F if t.get("source") == "qlognehvi"], i, sp, min(a.q, a.n_acq - n_acq),
                    mc=a.mc, restarts=a.restarts, raw=a.raw, alpha=a.alpha, seed=1000 * i + n_acq)
        t1 = time.time()
        for res in ev([bd.from_unit(u, SPACE) for u in U]):
            res["source"] = "qlognehvi"
            append(ff, res)
            F.append(res)
            n_acq += 1
        T = S + [t for t in F if t.get("source") == "qlognehvi"]
        print(f"fold {i} trial {n_acq:2d} HV(inner) {hv_inner(T, i, sp):.6f}  "
              f"(propose {t1 - t0:.0f} s, evaluate {time.time() - t1:.0f} s)", flush=True)
    T = S + [t for t in F if t.get("source") == "qlognehvi"]
    if not any(t.get("source") == "snapped" and "error" not in t for t in F):     # an errored snap is retried
        pk = select(T, i, sp)
        if pk is not None:
            res = ev([snap(pk["params"])])[0]
            res["source"] = "snapped"
            res["snapped_from"] = pk["params"]
            append(ff, res)
    if not any(t.get("source") == "snapped_dec" and "error" not in t for t in F):  # secondary rule (report only)
        pk = select(T, i, sp, rule="dec")
        if pk is not None:
            res = ev([snap(pk["params"])])[0]
            res["source"] = "snapped_dec"
            res["snapped_from"] = pk["params"]
            append(ff, res)
    print(f"fold {i} done", flush=True)


def child_args(a):
    """This process's speed flags, passed on to the per-fold processes of --parallel."""
    out = ["--n_acq", str(a.n_acq), "--q", str(a.q), "--mc", str(a.mc), "--restarts", str(a.restarts),
           "--raw", str(a.raw), "--alpha", str(a.alpha), "--eval_threads", str(a.eval_threads),
           "--torch_threads", str(a.torch_threads)]
    return out + (["--fast"] if a.fast else [])


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    sp = split()
    ev = Evaluator(a.q, a.fast, a.eval_threads, tag="shared")
    try:
        S = shared_stage(a, ev)
        if not a.parallel:
            for i in a.folds:
                with FoldLock(i):
                    run_fold(i, a, ev, S, sp)
    finally:
        ev.close()
    if a.parallel:
        procs = []
        for i in a.folds:
            log = open(OUT / f"fold{i}.log", "a")
            procs.append((i, log, subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "fold", "--fold", str(i),
                                                    *child_args(a)], stdout=log, stderr=subprocess.STDOUT)))
            print(f"fold {i} started (log {OUT / f'fold{i}.log'})", flush=True)
        try:
            for i, log, p in procs:
                p.wait()
                log.close()
                print(f"fold {i} process ended, exit code {p.returncode}", flush=True)
        finally:                                        # Ctrl+C or an error here: stop every fold and its workers
            for i, log, p in procs:
                if p.poll() is None:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) \
                        if os.name == "nt" else p.kill()
                    print(f"fold {i} process stopped", flush=True)
        if any(p.returncode for _, _, p in procs):
            sys.exit("a fold process failed; rerun the same command to resume")
    if set(a.folds) == set(range(5)):
        report()


class FoldLock:
    """runs/nested/fold<i>.lock, created exclusively: a second writer of the same fold refuses to start.
    (The original driver takes no lock, so stop it before resuming its folds with this one.)"""

    def __init__(self, i):
        self.f = OUT / f"fold{i}.lock"

    def __enter__(self):
        try:
            fd = os.open(self.f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            sys.exit(f"{self.f} exists: another process runs this fold (delete the file if that process is dead)")
        os.write(fd, f"pid {os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        self.f.unlink(missing_ok=True)


def fold_main(a):
    with FoldLock(a.fold):
        _fold_main(a)


def _fold_main(a):
    sp = split()
    S = load(OUT / "shared.jsonl")
    if len(S) < N_SHARED:
        sys.exit("shared design points missing: run the 'run' command first")
    ev = Evaluator(a.q, a.fast, a.eval_threads, tag=f"fold{a.fold}", as_is=True)
    try:
        run_fold(a.fold, a, ev, S, sp)
    finally:
        ev.close()


def report():
    sp = split()
    S = load(OUT / "shared.jsonl")
    shared = {t["source"]: t for t in S if t["source"] in ("deployed", "A", "pick_v1")}
    out = {"floors": FLOORS, "folds": [], "pooled_outer": {}}
    names = ("nested", "nested_decrule", "deployed")
    pooled = {n: {} for n in names}
    Jo = {n: [] for n in names}
    Ju = {n: [] for n in names}
    for i in range(5):
        F = load(OUT / f"fold{i}.jsonl")
        T = S + [t for t in F if t.get("source") == "qlognehvi"]
        def pick(rule, src):
            pk = select(T, i, sp, rule)
            sn = [t for t in F if t.get("source") == src and "error" not in t]
            if sn:
                v, c = inner_of(sn[0], i, sp)
                if ok_cons(c) and meets_floors(v):
                    return sn[0], True
            return pk, False
        chosen, snapped_used = pick("inv", "snapped")
        chosen_dec, snapped_used_dec = pick("dec", "snapped_dec")
        row = {"fold": i, "outer_bioregions": sp["bioregion_groups"][i], "outer_plot_folds": sp["plot_pairs"][i],
               "n_trials": len(T), "hv_inner": hv_inner(T, i, sp)}
        for name, t in (("nested", chosen), ("nested_decrule", chosen_dec), ("deployed", shared.get("deployed"))):
            if t is None or "error" in t:
                continue
            vi, ci = inner_of(t, i, sp)
            vo, co = outer_of(t, i, sp)
            row[name] = {"params": t["params"], "inner": vi, "outer": vo, "inner_cons": ci, "outer_cons": co}
            for r in t["regions"]:
                if r["bioregion"] in sp["bioregion_groups"][i]:
                    pooled[name][r["bioregion"]] = r
            Jo[name].append(vo["J"])
            Ju[name].append(vo["J_unw"])
        row["snapped_used"], row["snapped_used_dec"] = snapped_used, snapped_used_dec
        out["folds"].append(row)
    for name, P in pooled.items():
        if not P:
            continue
        R = list(P.values())
        med = lambda c: float(np.median([r[c] for r in R if r.get(c) is not None]))  # noqa: E731
        out["pooled_outer"][name] = {"J": float(np.mean(Jo[name])), "auc_tr": med("auc_tr"),
                                     "auc_inv": med("auc_inv_w"), "auc_adj": med("auc_adj"), "dec": med("dec"),
                                     "dec_nat": med("dec_nat"), "dec_old": med("dec_old"), "half_med": med("half_med"),
                                     "J_unw": float(np.mean(Ju[name])), "auc_inv_unw": med("auc_inv"),
                                     "d_good_km": med("d_good_km"), "d_bad_km": med("d_bad_km"),
                                     "n_bioregions": len(R), "n_inv": sum(r.get("auc_inv") is not None for r in R),
                                     "per_bioregion": {b: {c: r.get(c) for c in ("auc_tr", "auc_inv", "auc_inv_w", "auc_adj")}
                                                       for b, r in P.items()}}
    (OUT / "report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({n: {k: v for k, v in d.items() if k != "per_bioregion"} for n, d in out["pooled_outer"].items()},
                     indent=1, default=float))
    for nm in ("nested", "nested_decrule"):
        for r in out["folds"]:
            if nm in r:
                print(nm, r["fold"], r[nm]["params"], "inner", {k: round(v, 3) for k, v in r[nm]["inner"].items()},
                      "outer", {k: round(v, 3) for k, v in r[nm]["outer"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--n_acq", type=int, default=48)
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--mc", type=int, default=32)          # v2: benchmark 2026-11-10, see docstring
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--raw", type=int, default=512)
    ap.add_argument("--alpha", type=float, default=1e-4)
    ap.add_argument("--eval_threads", type=int, default=0)
    ap.add_argument("--torch_threads", type=int, default=0)
    a = ap.parse_args()
    a.folds = [int(x) for x in a.folds.split(",")]
    if len(set(a.folds)) != len(a.folds) or not set(a.folds) <= set(range(5)):
        sys.exit(f"--folds must be distinct values in 0-4, got {a.folds}")
    if a.parallel and a.cmd == "run":                   # 5 drivers + 10 workers on 12 cores: cap threads by default
        a.torch_threads = a.torch_threads or 2
        a.eval_threads = a.eval_threads or 2
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    {"run": run, "fold": fold_main, "report": lambda a: report()}[a.cmd](a)
