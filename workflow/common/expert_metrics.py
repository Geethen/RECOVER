"""Ranking metrics for the expert-labelled thicket points: class-pair AUCs per thicket type and a paired cell bootstrap.

J is the mean of the three class-pair AUCs (intact/severe, intact/moderate, moderate/severe), averaged over the
three thicket types (arid, mesic, valley). An AUC of 1 means every point of the first (less degraded) class has a
higher DoR (scores as less degraded) than every point of the second. The bootstrap resamples 5 km cells, not points, so that
spatially clustered points do not make the confidence interval too narrow.

Inputs: score vectors and expert labels passed in by the caller (no files are read here).
Outputs: none (functions return AUCs, J and bootstrap intervals).
Imported by workflow/evaluation/expert_points.py.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

SEED, N_BOOT, CELL_M = 7, 1000, 5_000.0

PAIRS = [("intact", "severe"), ("intact", "moderate"), ("moderate", "severe")]

TYPES = ["AridThicket", "MesicThicket", "ValleyThicket"]

def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

class Evaluator:
    """AUC pairs per type for a score vector over a probe set with labels (cls, efg)."""

    def __init__(self, cls, efg, mask=None):
        self.cls, self.efg = cls, efg
        self.mask = np.ones(len(cls), bool) if mask is None else mask
        self.idx = {(t, p): (np.flatnonzero(self.mask & (efg == t) & (cls == p[0])),
                             np.flatnonzero(self.mask & (efg == t) & (cls == p[1])))
                    for t in TYPES for p in PAIRS}

    def table(self, s):
        return {(t, p): auc(s[a], s[b]) for (t, p), (a, b) in self.idx.items()}

    def J(self, s):
        return float(np.nanmean(list(self.table(s).values())))

def paired_boot(cls, efg, xy, sa, sb, groups=("all",) + tuple(TYPES), seed=SEED):
    """Cell-bootstrap CI for J(sa) - J(sb) on a probe set, overall and per type."""
    cells = (np.floor(xy[:, 0] / CELL_M).astype(np.int64) * 100_000 + np.floor(xy[:, 1] / CELL_M).astype(np.int64))
    u, inv = np.unique(cells, return_inverse=True)
    by = [np.flatnonzero(inv == i) for i in range(len(u))]
    rng = np.random.default_rng(seed)
    res = {}
    draws = [np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(N_BOOT)]

    def j(s, ii, g):
        e = Evaluator(cls[ii], efg[ii], None if g == "all" else (efg[ii] == g))
        return e.J(s[ii])
    for g in groups:
        full = j(sa, np.arange(len(cls)), g) - j(sb, np.arange(len(cls)), g)
        dd = np.array([j(sa, ii, g) - j(sb, ii, g) for ii in draws])
        res[g] = {"diff": float(full), "ci": [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]}
    return res
