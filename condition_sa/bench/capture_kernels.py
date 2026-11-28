"""Run 04's loop on a few stands and pickle the real inputs of the hot kernels."""
import os
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "pipeline" / "scripts"))
import condition.score as S  # noqa: E402

OUT = ROOT / "bench" / "kernels.pkl"
rec = {"boot": [], "cos": [], "ci": []}
_boot, _cos, _ci = S._boot_knn_mean, S.cosine_dist_matrix, S.cluster_bootstrap_ci


def boot(table, n_boot, k, rng):
    state = rng.bit_generator.state
    out = _boot(table, n_boot, k, rng)
    rec["boot"].append((np.array(table), n_boot, k, state, out))
    return out


def cos(p, q):
    out = _cos(p, q)
    if len(rec["cos"]) < 60:
        rec["cos"].append((np.array(p), np.array(q)))
    else:
        rec["cos"].append((p.shape, q.shape))
    return out


def ci(d_g, g_cluster, d_b, b_cluster, k, n_boot, rng, bk=None):
    state = rng.bit_generator.state
    out = _ci(d_g, g_cluster, d_b, b_cluster, k, n_boot, rng, bk=bk)
    rec["ci"].append((np.array(d_g), np.array(g_cluster), np.array(d_b),
                      np.array(b_cluster), k, n_boot, state,
                      None if bk is None else np.array(bk), out))
    return out


S._boot_knn_mean, S.cosine_dist_matrix, S.cluster_bootstrap_ci = boot, cos, ci
os.environ.setdefault("SA_BENCH_STANDS", "12")
os.environ.setdefault("SA_BENCH_OUT", str(ROOT / "bench" / "capture12"))
sys.argv = ["04_condition.py", "--keep-cleared-donors", "--pool-by-type", ""]
mod = sys.modules
# 04 imports the names directly, so patch its namespace after import by running
# it with the patched module already loaded.
runpy.run_path(str(ROOT / "pipeline" / "scripts" / "04_condition.py"), run_name="__main__")
OUT.write_bytes(pickle.dumps(rec))
print("captured", {k: len(v) for k, v in rec.items()}, "->", OUT)
