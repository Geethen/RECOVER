"""The old-field interval kernels (src/oldfield.rs) against the numpy / numba path of workflow/scoring/score_oldfields.py, bit for bit.

The references below are copies of score_oldfields.sorted_dists / boot_topk / multiplicities / shifts and
scorer.ratios / combine / knn_mean (with the k-d tree exclusion), in plain numpy so the test has no numba
or scipy dependency beyond cKDTree.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import condition_rs  # noqa: E402

EXCL, K, L, B, EPS = 3000.0, 25, 400, 200, 1e-12


def sorted_dists(Zq, xyq, Zr, xyr, L=L):
    D = 1.0 - Zq @ Zr.T
    ex = cKDTree(xyq).sparse_distance_matrix(cKDTree(xyr), EXCL, output_type="ndarray")
    if len(ex):
        D[ex["i"], ex["j"]] = np.inf
    L = min(L, D.shape[1])
    I = np.argpartition(D, L - 1, axis=1)[:, :L] if L < D.shape[1] else np.tile(np.arange(D.shape[1]), (len(D), 1))
    Ds = np.take_along_axis(D, I, 1)
    o = np.argsort(Ds, axis=1, kind="stable")
    return np.take_along_axis(Ds, o, 1).astype(np.float64), np.take_along_axis(I, o, 1)


def boot_topk(D, I, mult, k):
    out = np.full((mult.shape[0], D.shape[0]), np.nan)
    for b in range(mult.shape[0]):
        for r in range(D.shape[0]):
            s, c = 0.0, 0
            for j in range(D.shape[1]):
                d = D[r, j]
                if not np.isfinite(d):
                    break
                w = int(mult[b, I[r, j]])
                if w == 0:
                    continue
                t = min(w, k - c)
                s += t * d
                c += t
                if c == k:
                    break
            if c == k:
                out[b, r] = s / k
    return out


def multiplicities(n, rng, B=B):
    idx = rng.integers(0, n, size=(B, n)) + (np.arange(B) * n)[:, None]
    return np.bincount(idx.ravel(), minlength=B * n).reshape(B, n).astype(np.int16)


def combine(R, how, terms):
    T = [R[t] for t in terms if t in R]
    if how == "mean":
        return np.mean(T, axis=0)
    if how == "min":
        return np.min(T, axis=0)
    return len(T) / np.sum([1.0 / np.maximum(x, EPS) for x in T], axis=0)


def unit(n, rng):
    Z = rng.standard_normal((n, 64)).astype(np.float32)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def case(seed, n, m, span=2e4):
    rng = np.random.default_rng(seed)
    Zq, Zr = unit(n, rng), unit(m, rng)
    # 10 m grid coordinates, so exact 3 km distances occur (the exclusion boundary is inclusive)
    xyq = np.round(rng.uniform(0, span, (n, 2)), -1)
    xyr = np.round(rng.uniform(0, span, (m, 2)), -1)
    xyr[:3] = (xyq[0] + np.array([[3000.0, 0.0], [1800.0, 2400.0], [0.0, 3000.0 + 1e-9]]))[:min(m, 3)]
    return rng, Zq, Zr, xyq, xyr


def test_available():
    assert condition_rs.AVAILABLE


@pytest.mark.parametrize("n,m", [(1, 30), (5, 26), (16, 300), (16, 900), (3, 2000), (16, 5000)])
def test_boot_prefix_matches_numpy(n, m):
    rng, Zq, Zr, xyq, xyr = case(n * 1000 + m, n, m)
    mult = multiplicities(m, rng)
    ref = boot_topk(*sorted_dists(Zq, xyq, Zr, xyr), mult, K)
    got = condition_rs.oldfield_boot_prefix(Zq @ Zr.T, xyq, xyr, EXCL, L, mult, K)
    np.testing.assert_array_equal(got, ref)


def test_boot_prefix_long_walk():
    """Sparse counts force walks past the first 128 prefix entries (the staged prefix)."""
    rng, Zq, Zr, xyq, xyr = case(7, 8, 1500)
    mult = (rng.random((B, 1500)) < 0.05).astype(np.int16)
    ref = boot_topk(*sorted_dists(Zq, xyq, Zr, xyr), mult, K)
    got = condition_rs.oldfield_boot_prefix(Zq @ Zr.T, xyq, xyr, EXCL, L, mult, K)
    np.testing.assert_array_equal(got, ref)
    assert np.isnan(ref).any() and np.isfinite(ref).any()


@pytest.mark.parametrize("m", [1, 2, 40, 777, 4000])
def test_boot_prefix_rng_matches_two_step(m):
    rng, Zq, Zr, xyq, xyr = case(m, 4, m)
    a, b = np.random.default_rng([42, m]), np.random.default_rng([42, m])
    ref = condition_rs.oldfield_boot_prefix(Zq @ Zr.T, xyq, xyr, EXCL, L, multiplicities(m, a), min(K, m))
    got = condition_rs.oldfield_boot_prefix_rng(Zq @ Zr.T, xyq, xyr, EXCL, L, b, B, min(K, m))
    np.testing.assert_array_equal(got, ref)
    assert a.bit_generator.state == b.bit_generator.state
    assert a.integers(0, 10**9) == b.integers(0, 10**9)


@pytest.mark.parametrize("n,m", [(1, 30), (40, 300), (2100, 120), (700, 2000)])
def test_excl_topk_matches_knn_mean(n, m):
    _, Zq, Zr, xyq, xyr = case(n + m, n, m, span=8e3)
    S = Zq @ np.ascontiguousarray(Zr.T)
    ex = cKDTree(xyq).sparse_distance_matrix(cKDTree(xyr), EXCL, output_type="ndarray")
    Sm = S.copy()
    Sm[ex["i"], ex["j"]] = -2.0
    top = -np.sort(-Sm, axis=1)[:, :K]
    ref = (np.cumsum((np.float32(1.0) - top).astype(np.float64), axis=1)[:, -1] / K).astype(np.float32)
    ref[(m - np.bincount(ex["i"], minlength=n)) < K] = np.nan
    np.testing.assert_array_equal(condition_rs.oldfield_excl_topk(S, xyq, xyr, EXCL, K), ref)


@pytest.mark.parametrize("terms", [("conv",), ("conv", "adj"), ("conv", "adj", "niaps")])
@pytest.mark.parametrize("n", [1, 16])
def test_cell_shifts_matches_numpy(terms, n):
    rng = np.random.default_rng(len(terms) * 10 + n)
    mg = rng.uniform(0.2, 0.6, (B, n))
    mb = {t: rng.uniform(0.2, 0.6, (B, n)) for t in terms}
    mb["conv"][rng.random((B, n)) < 0.02] = np.nan
    R = {t: v / (mg + v + EPS) for t, v in mb.items()}
    variants = {"": terms, "noniaps_": tuple(t for t in terms if t != "niaps")}
    combos = [(v, a) for v in variants for a in ("min", "mean", "harm")]
    point = {c: combine(R, c[1], variants[c[0]]).mean(0).astype(np.float32) for c in combos}
    ref = []
    for c in combos:
        d = (combine(R, c[1], variants[c[0]]) - point[c][None, :]).ravel()
        ref.append(np.nanquantile(d, [0.025, 0.975]) if np.isfinite(d).any() else [np.nan, np.nan])
    got = condition_rs.oldfield_cell_shifts(mg, np.stack([mb[t] for t in terms]), np.stack([point[c] for c in combos]),
                                      [[t in variants[v] for t in terms] for v, _ in combos], [a for _, a in combos], EPS)
    np.testing.assert_array_equal(got, np.array(ref))
