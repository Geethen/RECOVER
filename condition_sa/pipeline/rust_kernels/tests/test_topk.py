import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import condition_rs  # noqa: E402


def reference(g, k):
    """The numba loop in numpy: k largest g, 1 - g in float32, summed left to right in float64."""
    top = -np.sort(-g, axis=1)[:, :k]
    terms = (np.float32(1.0) - top).astype(np.float64)
    return (np.cumsum(terms, axis=1)[:, -1] / k).astype(np.float32)


def test_available():
    assert condition_rs.AVAILABLE


@pytest.mark.parametrize("n_threads", [1, 3, 0])
@pytest.mark.parametrize("k", [1, 8, 32])
def test_topk_matches_reference_bitwise(k, n_threads):
    g = np.random.default_rng(k).random((1003, 257), dtype=np.float32)
    got = condition_rs.topk_mean_rows(g, k, n_threads)
    np.testing.assert_array_equal(got, reference(g, k))


def test_bad_k_raises():
    with pytest.raises(ValueError):
        condition_rs.topk_mean_rows(np.zeros((2, 3), np.float32), 4)


def test_empty_input_returns_empty_float32():
    got = condition_rs.topk_mean_rows(np.empty((0, 3), np.float32), 1)
    assert got.dtype == np.float32
    assert got.shape == (0,)
