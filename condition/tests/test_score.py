"""The condition step: direction of the score, the vectorised path, self-scoring."""
import numpy as np
import pandas as pd
import pytest
from condition.core import classify, cosine_dists_to_set, knn_score
from condition.score import (
    _boot_knn_mean,
    _cluster_knn_table,
    calibrate_threshold,
    cosine_dist_matrix,
    frac_below,
    knn_mean,
    score_matrix,
    score_stand_year,
    summarise_pixels,
)


def _cloud(centre, n, rng, spread=0.05):
    return rng.normal(centre, spread, (n, 64))


def test_dor_is_high_near_the_good_pool_and_low_near_the_bad_pool():
    rng = np.random.default_rng(0)
    good = _cloud(np.r_[1.0, np.zeros(63)], 50, rng)
    bad = _cloud(np.r_[-1.0, np.zeros(63)], 50, rng)
    near_good = score_stand_year(good, good, bad, n_boot=200, rng=rng)
    near_bad = score_stand_year(bad, good, bad, n_boot=200, rng=rng)
    assert near_good["dor"] > 0.9
    assert near_bad["dor"] < 0.1
    assert near_good["ci_lo"] <= near_good["dor"] <= near_good["ci_hi"]


def test_the_vectorised_score_matches_the_vendored_scalar_path():
    """The whole per-pixel design rests on this being the same maths."""
    rng = np.random.default_rng(0)
    probes = rng.normal(size=(64, 64))
    good = _cloud(np.r_[1.0, np.zeros(63)], 120, rng)
    bad = _cloud(np.r_[-1.0, np.zeros(63)], 90, rng)

    dor, m_g, m_b = score_matrix(probes, good, bad, k=5)
    want = np.array([
        knn_score(cosine_dists_to_set(x, good), cosine_dists_to_set(x, bad), 5)
        for x in probes
    ])
    assert np.allclose(dor, want, atol=1e-6)
    assert np.all((m_b / (m_g + m_b)) == pytest.approx(dor, abs=1e-6))


def test_cosine_dist_matrix_matches_the_vendored_per_probe_distances():
    rng = np.random.default_rng(1)
    probes, pool = rng.normal(size=(7, 64)), rng.normal(size=(11, 64))
    got = cosine_dist_matrix(probes, pool)
    want = np.array([cosine_dists_to_set(x, pool) for x in probes])
    assert np.allclose(got, want, atol=1e-6)


def test_knn_mean_takes_the_k_smallest_not_the_first_k():
    d = np.array([[9.0, 1.0, 8.0, 2.0, 7.0]])
    assert knn_mean(d, 2)[0] == pytest.approx(1.5)


def test_unscoreable_when_a_pool_is_thinner_than_k():
    rng = np.random.default_rng(0)
    good = _cloud(np.r_[1.0, np.zeros(63)], 50, rng)
    bad = _cloud(np.r_[-1.0, np.zeros(63)], 3, rng)
    dor, _, _ = score_matrix(rng.normal(size=(4, 64)), good, bad, k=5)
    assert np.isnan(dor).all(), "must report NaN, never score on fewer than k refs"
    res = score_stand_year(good, good, bad, k=5, n_boot=50, rng=rng)
    assert np.isnan(res["dor"])


def test_classify_refuses_to_call_a_site_whose_ci_straddles_the_threshold():
    assert classify(0.6, 0.55, 0.65, 0.5) == "regenerating"
    assert classify(0.4, 0.35, 0.45, 0.5) == "degraded"
    assert classify(0.5, 0.4, 0.6, 0.5) == "indistinguishable"
    assert classify(np.nan, np.nan, np.nan, 0.5) == "no_data"


def test_calibrate_threshold_finds_a_perfect_split():
    cal = calibrate_threshold(pd.Series([0.1, 0.2, 0.8, 0.9]),
                              pd.Series(["bad", "bad", "good", "good"]))
    assert cal["youden_j"] == pytest.approx(1.0)
    assert 0.2 < cal["threshold"] <= 0.8


def test_calibrate_threshold_reports_no_separation_as_such():
    s = pd.Series([0.5, 0.5, 0.5, 0.5])
    y = pd.Series(["bad", "good", "bad", "good"])
    assert calibrate_threshold(s, y)["youden_j"] == pytest.approx(0.0)


def test_the_stand_summary_is_a_distribution_not_a_mean():
    """Half a stand clearcut: the median must not land in the empty middle."""
    pix = pd.DataFrame({
        "poly_id": ["A"] * 10, "year": [2025] * 10,
        "dor_local": [0.1] * 5 + [0.9] * 5,
    })
    out = summarise_pixels(pix, "dor_local", threshold=0.5).iloc[0]
    assert out["dor_local_n_pixels"] == 10
    assert out["dor_local_frac_poor"] == pytest.approx(0.5)
    assert out["dor_local_p25"] == pytest.approx(0.1)
    assert out["dor_local_p75"] == pytest.approx(0.9)


def test_per_pixel_scores_expose_sub_stand_variation_a_polygon_mean_hides():
    rng = np.random.default_rng(3)
    good = _cloud(np.r_[1.0, np.zeros(63)], 60, rng)
    bad = _cloud(np.r_[-1.0, np.zeros(63)], 60, rng)
    # A stand that is half intact and half converted.
    stand = np.vstack([_cloud(np.r_[1.0, np.zeros(63)], 30, rng),
                       _cloud(np.r_[-1.0, np.zeros(63)], 30, rng)])
    dor, _, _ = score_matrix(stand, good, bad, k=5)
    assert dor[:30].min() > 0.8 and dor[30:].max() < 0.2
    mean_score = score_stand_year(stand, good, bad, n_boot=100, rng=rng)["dor"]
    assert 0.2 < mean_score < 0.8, "the polygon mean describes neither half"


# ---------------------------------------------------------------------------
# The 2026-09-09 speed work. Each of these pins a rewritten hot path against the
# implementation it replaced, because the rewrite was only worth doing if the
# numbers do not move: `04_condition.py` went from 48.7 min to 8.1 min and the
# shipped outputs have to come back unchanged.
# ---------------------------------------------------------------------------

def _cluster_knn_table_loop(d, cluster, k):
    """The original: one boolean mask per cluster."""
    u, inv = np.unique(cluster, return_inverse=True)
    out = np.full((len(u), k), np.inf)
    for j in range(len(u)):
        v = np.sort(np.asarray(d, float)[inv == j])[:k]
        out[j, : len(v)] = v
    return out


def _boot_knn_mean_gather(table, n_boot, k, rng):
    """The original: gather the whole resampled pool and partition it."""
    c = len(table)
    idx = rng.integers(0, c, size=(n_boot, c))
    pool = np.asarray(table, float)[idx].reshape(n_boot, c * k)
    return np.partition(pool, k - 1, axis=1)[:, :k].mean(axis=1)


def _calibrate_threshold_loop(scores, labels, grid=None):
    """The original: a pass over the labels per grid point."""
    m = labels.isin(["good", "bad"]) & np.isfinite(scores)
    s, y = scores[m].to_numpy(), (labels[m] == "good").to_numpy()
    if grid is None:
        grid = np.linspace(np.nanmin(s), np.nanmax(s), 401)
    best = {"threshold": np.nan, "youden_j": -np.inf}
    for t in grid:
        pred = s >= t
        tpr = float((pred & y).sum() / y.sum())
        tnr = float((~pred & ~y).sum() / (~y).sum())
        j = tpr + tnr - 1.0
        if j > best["youden_j"]:
            best = {"threshold": float(t), "youden_j": float(j),
                    "sensitivity": tpr, "specificity": tnr}
    best["n_good"], best["n_bad"] = int(y.sum()), int((~y).sum())
    return best


@pytest.mark.parametrize("n_clusters,n_pool,k", [
    (1046, 2000, 25),      # the deployed transformed pool
    (32, 1138, 25),        # the deployed local good pool
    (143, 1757, 25),       # the deployed global good pool
    (3, 40, 5), (1, 10, 5), (400, 400, 1), (60, 300, 60),
])
def test_cluster_knn_table_matches_the_per_cluster_loop(n_clusters, n_pool, k):
    rng = np.random.default_rng(n_clusters + k)
    cluster = rng.integers(0, n_clusters, n_pool).astype(object)
    d = np.abs(rng.normal(size=n_pool))
    want = _cluster_knn_table_loop(d, cluster, k)
    got = _cluster_knn_table(d, cluster, k)
    np.testing.assert_array_equal(np.isinf(want), np.isinf(got))
    np.testing.assert_array_equal(want[np.isfinite(want)], got[np.isfinite(got)])


@pytest.mark.parametrize("n_clusters,n_pool,k", [
    (1046, 2000, 25), (32, 1138, 25), (143, 1757, 25),
    (3, 40, 5), (2, 10, 5), (400, 400, 1), (250, 260, 25),
])
def test_boot_knn_mean_matches_the_gather_and_partition_path(n_clusters, n_pool, k):
    """Same RNG draw in, same numbers out -- the whole point of the rewrite.

    Only the summation order changes (a cumulative sum over sorted candidates
    rather than a mean over a partitioned block), so the tolerance is float64
    rounding and not an approximation budget.
    """
    rng = np.random.default_rng(n_clusters * 7 + k)
    cluster = rng.integers(0, n_clusters, n_pool).astype(object)
    table = _cluster_knn_table(np.abs(rng.normal(size=n_pool)), cluster, k)
    want = _boot_knn_mean_gather(table, 500, k, np.random.default_rng(99))
    got = _boot_knn_mean(table, 500, k, np.random.default_rng(99))
    np.testing.assert_array_equal(np.isfinite(want), np.isfinite(got))
    f = np.isfinite(want)
    np.testing.assert_allclose(want[f], got[f], rtol=0, atol=1e-12)


def test_boot_knn_mean_is_exact_when_the_candidate_prefix_is_too_short(monkeypatch):
    """The prefix is a speed knob, never an approximation.

    Crushing it to its floor forces the fallback on draws whose k smallest are
    not all inside the prefix; the answers must not move.
    """
    import condition.score as sc
    rng = np.random.default_rng(3)
    cluster = rng.integers(0, 900, 2400).astype(object)
    table = _cluster_knn_table(np.abs(rng.normal(size=2400)), cluster, 25)
    want = _boot_knn_mean_gather(table, 400, 25, np.random.default_rng(1))
    monkeypatch.setattr(sc, "_BOOT_CANDIDATES", 0)
    got = sc._boot_knn_mean(table, 400, 25, np.random.default_rng(1))
    np.testing.assert_allclose(want, got, rtol=0, atol=1e-12)


def test_calibrate_threshold_matches_the_grid_loop_including_ties():
    rng = np.random.default_rng(0)
    for _trial in range(40):
        n = int(rng.integers(6, 300))
        labels = pd.Series(np.where(rng.random(n) < 0.3, "bad", "good"))
        if labels.nunique() < 2:
            continue
        # rounded scores put many stands on the same value, which is where a
        # first-maximum tie-break can diverge from an argmax one
        scores = pd.Series(rng.normal(0.55, 0.06, n).round(2))
        assert calibrate_threshold(scores, labels) == \
            _calibrate_threshold_loop(scores, labels)


def test_prebuilt_pools_give_the_same_stand_interval():
    """`04_condition.py` hands in the probe and the transformed side once per
    stand-year instead of rebuilding them once per scope. Same numbers."""
    from condition.score import bad_side, stand_probe
    from condition.whiten import fit_whitener

    rng = np.random.default_rng(0)
    whit = fit_whitener(rng.normal(size=(3000, 64)).astype(np.float32))
    probes = rng.normal(size=(120, 64)).astype(np.float32)
    good = rng.normal(size=(600, 64)).astype(np.float32)
    bad = rng.normal(size=(900, 64)).astype(np.float32)
    g_cl = np.repeat(np.arange(20), 30).astype(object)
    b_cl = rng.integers(0, 300, 900).astype(object)

    plain = score_stand_year(probes, good, bad, k=25, n_boot=400,
                             rng=np.random.default_rng(5), transform=whit,
                             good_cluster=g_cl, bad_cluster=b_cl)
    probe = stand_probe(probes, whit)
    fast = score_stand_year(probes, good, bad, k=25, n_boot=400,
                            rng=np.random.default_rng(5), transform=whit,
                            good_cluster=g_cl, bad_cluster=b_cl,
                            probe=probe, good_t=whit(good), bad_t=whit(bad),
                            bad_knn=bad_side(probe, whit(bad), b_cl, 25))
    for key in ("dor", "ci_lo", "ci_hi", "n_good", "n_bad"):
        assert plain[key] == pytest.approx(fast[key], abs=1e-12), key


def test_unscored_pixels_are_not_counted_as_not_poor():
    pix = pd.DataFrame({
        "poly_id": ["A"] * 4 + ["B"] * 2, "year": [2022] * 6,
        "dor_local": [0.1, 0.9, np.nan, np.nan, np.nan, np.nan],
    })
    out = summarise_pixels(pix, "dor_local", threshold=0.5).set_index("poly_id")
    assert out.loc["A", "dor_local_frac_poor"] == pytest.approx(0.5)
    assert np.isnan(out.loc["B", "dor_local_frac_poor"])
    # a per-pixel threshold that is missing (abstained block) also drops out
    fp = frac_below(pix.iloc[:2], "dor_local", np.array([0.5, np.nan]))
    assert fp.iloc[0] == pytest.approx(1.0)
