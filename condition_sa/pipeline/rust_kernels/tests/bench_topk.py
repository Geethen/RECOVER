"""Rust vs numpy timing for topk_mean_rows (numba is not in this env)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))
import condition_rs  # noqa: E402
from test_topk import reference  # noqa: E402

g = np.random.default_rng(0).random((20_000, 2_000), dtype=np.float32)
k = 32
for name, fn in [("numpy", lambda: reference(g, k)),
                 ("rust 1 thread", lambda: condition_rs.topk_mean_rows(g, k, 1)),
                 ("rust all cores", lambda: condition_rs.topk_mean_rows(g, k))]:
    fn()
    t = time.perf_counter()
    fn()
    print(f"{name:>15}: {time.perf_counter() - t:.3f} s")
