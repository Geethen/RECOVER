"""Kernel-level timing + exactness: original deploy score.py vs this copy, on captured inputs."""
import importlib.util
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
import condition.score as NEW  # noqa: E402

ORIG_PATH = Path(r"P:\156004_08_effektovervaking_2026_2030_opsjon_2_fjernmaling"
                 r"\Geethen_forests\condition\deploy\src\condition\score.py")
spec = importlib.util.spec_from_file_location("orig_score", ORIG_PATH)
OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)

rec = pickle.loads((ROOT / "bench" / "kernels.pkl").read_bytes())


def rng_at(state):
    g = np.random.default_rng()
    g.bit_generator.state = state
    return g


def timeit(fn, reps=3):
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


# warm the JIT
tbl, nb, k, st, _ = rec["boot"][1]
NEW._boot_knn_mean(tbl, nb, k, rng_at(st))
NEW.knn_mean_unit(NEW.unit_rows(np.ones((4, 64))), NEW.unit_rows(np.ones((30, 64))), 25)

# ---- bootstrap: every captured call, bit-exact + time -----------------------
t_old = t_new = 0.0
n_bad = 0
for tbl, nb, k, st, ref in rec["boot"]:
    a = OLD._boot_knn_mean(tbl, nb, k, rng_at(st))
    b = NEW._boot_knn_mean(tbl, nb, k, rng_at(st))
    n_bad += not np.array_equal(a, b, equal_nan=True)
    t_old += timeit(lambda: OLD._boot_knn_mean(tbl, nb, k, rng_at(st)), 1)
    t_new += timeit(lambda: NEW._boot_knn_mean(tbl, nb, k, rng_at(st)), 1)
print(f"_boot_knn_mean  {len(rec['boot'])} calls: old {t_old:.2f}s new {t_new:.2f}s "
      f"x{t_old / t_new:.1f}  mismatching calls: {n_bad}")

# ---- whole CI incl. RNG-stream consumption ----------------------------------
n_bad = 0
t_old = t_new = 0.0
for d_g, gc, d_b, bc, k, nb, st, bk, ref in rec["ci"]:
    ga, gb = rng_at(st), rng_at(st)
    a = OLD.cluster_bootstrap_ci(d_g, gc, d_b, bc, k, nb, ga, bk=bk)
    b = NEW.cluster_bootstrap_ci(d_g, gc, d_b, bc, k, nb, gb, bk=bk)
    n_bad += (a != b and not all(np.isnan(x) and np.isnan(y) for x, y in zip(a, b))) \
        or ga.bit_generator.state != gb.bit_generator.state
    t_old += timeit(lambda: OLD.cluster_bootstrap_ci(d_g, gc, d_b, bc, k, nb, rng_at(st), bk=bk), 1)
    t_new += timeit(lambda: NEW.cluster_bootstrap_ci(d_g, gc, d_b, bc, k, nb, rng_at(st), bk=bk), 1)
print(f"cluster_bootstrap_ci {len(rec['ci'])} calls: old {t_old:.2f}s new {t_new:.2f}s "
      f"x{t_old / t_new:.1f}  mismatches (value or rng state): {n_bad}")

# ---- pixel kNN: cosine + knn_mean vs fused ----------------------------------
t_old = t_new = 0.0
maxdiff = 0.0
for p, q in (c for c in rec["cos"] if isinstance(c[0], np.ndarray)):
    a = OLD.knn_mean(OLD.cosine_dist_matrix(p, q), 25)
    pu, qu = NEW.unit_rows(p), NEW.unit_rows(q)
    b = NEW.knn_mean_unit(pu, qu, 25)
    maxdiff = max(maxdiff, float(np.max(np.abs(a - b))))
    t_old += timeit(lambda: OLD.knn_mean(OLD.cosine_dist_matrix(p, q), 25))
    t_new += timeit(lambda: NEW.knn_mean_unit(NEW.unit_rows(p), NEW.unit_rows(q), 25))
print(f"pixel knn (sampled calls): old {t_old:.3f}s new {t_new:.3f}s x{t_old / t_new:.1f}  "
      f"max |diff| {maxdiff:.2e}")

big = max((c for c in rec["cos"] if isinstance(c[0], np.ndarray)), key=lambda c: len(c[0]))
if len(big[0]) < 1000:  # captured sample holds no large stand -> synthesise one
    rng = np.random.default_rng(0)
    big = (rng.standard_normal((5595, 64)).astype(np.float32), big[1])
p, q = big
to = timeit(lambda: OLD.knn_mean(OLD.cosine_dist_matrix(p, q), 25))
tn = timeit(lambda: NEW.knn_mean_unit(NEW.unit_rows(p), NEW.unit_rows(q), 25))
print(f"pixel knn, one {p.shape[0]}x{q.shape[0]} call: old {to * 1e3:.1f}ms new {tn * 1e3:.1f}ms x{to / tn:.1f}")
