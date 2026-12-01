"""Smoke tests for the article workflow (no data, no network).

* every script in workflow/ compiles, and the shared modules import;
* the README's own-area example runs on synthetic embeddings;
* the map-layer exporter (workflow/maps/export_layers.py): class rule, integer encoding (no silent clipping),
  and a tiny synthetic multi-band COG written, read back pixel by pixel and counted block by block.
"""
import py_compile
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]          # repository root
WORKFLOW = ROOT / "workflow"
sys.path.insert(0, str(WORKFLOW / "common"))
import paths  # noqa: E402


@pytest.mark.parametrize("script", sorted(p.relative_to(ROOT).as_posix() for p in WORKFLOW.rglob("*.py")))
def test_workflow_scripts_compile(script):
    py_compile.compile(str(ROOT / script), doraise=True)


def test_task_scripts_exist():
    import re
    txt = (ROOT / "pixi.toml").read_text(encoding="utf-8")
    for s in set(re.findall(r"python (workflow/[\w/]+\.py)", txt)):
        assert (ROOT / s).exists(), s


def test_shared_modules_import():
    import pools, scorer, shared, spline, expert_metrics  # noqa: F401


def test_readme_own_area_example():
    from condition.whiten import fit_whitener
    from condition.core import cosine_dists_to_set, knn_score, bootstrap_ci, classify
    rng = np.random.default_rng(0)
    X_natural, X_converted = rng.normal(1, 1, (300, 64)), rng.normal(-1, 1, (300, 64))
    X_sites = np.vstack([rng.normal(1, 1, (3, 64)), rng.normal(-1, 1, (3, 64))])
    whiten = fit_whitener(np.vstack([X_natural, X_sites]), shrink=0.625)
    G, B, S = whiten(X_natural), whiten(X_converted), whiten(X_sites)
    out = []
    for site in S:
        dor, lo, hi = bootstrap_ci(lambda g, b: knn_score(g, b, 25), cosine_dists_to_set(site, G),
                                   cosine_dists_to_set(site, B), n_boot=50, rng=rng)
        assert 0 <= lo <= dor <= hi <= 1
        out.append((dor, classify(dor, lo, hi, 0.5)))
    assert min(d for d, _ in out[:3]) > max(d for d, _ in out[3:])     # natural-like sites score higher
    assert all(c in ("regenerating", "indistinguishable", "degraded") for _, c in out)


@pytest.fixture(scope="module")
def gl():
    return paths.load_script("maps/export_layers.py", "export_layers")


def test_classify(gl):
    lo = np.array([0.6, 0.3, 0.45, np.nan])
    hi = np.array([0.7, 0.4, 0.55, 0.5])
    thr = np.array([0.5, 0.5, 0.5, 0.5])
    assert list(gl.classify(lo, hi, thr)) == ["good", "poor", "indistinguishable", "no_data"]


def test_encode_roundtrip_and_nodata(gl):
    v = np.array([0.0, 0.12344, 0.99996, np.nan])
    st = gl.encode(v, 1e-4, "uint16", 65535, "t")
    assert st.dtype == np.uint16
    assert st[-1] == 65535
    assert np.abs(st[:3] * 1e-4 - v[:3]).max() <= 0.5e-4 + 1e-12


def test_encode_refuses_out_of_range(gl):
    with pytest.raises(SystemExit):
        gl.encode(np.array([400.0]), 0.01, "int16", -32768, "gpp_slope")


def test_tiny_cog_roundtrip(gl, tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.setattr(gl, "B", 16)                 # small blocks for a small grid
    W, H = 40, 30
    tf = from_origin(20.0, -25.0, 0.01, 0.01)
    rng = np.random.default_rng(1)
    cells = rng.choice(W * H, 200, replace=False)
    rows, cols = (cells // W).astype(np.int64), (cells % W).astype(np.int64)
    f = "classes_2022"
    arrs = [rng.integers(1, 4, 200).astype(np.uint8), rng.integers(1, 7, 200).astype(np.uint8),
            rng.integers(1, 8, 200).astype(np.uint8)]
    arrs[0][:20] = 0                                 # no condition class on some pixels (unreported)
    tmp, out = tmp_path / "t.tif", tmp_path / f"{f}.tif"
    n, _ = gl.write_tmp(tmp, f, rows, cols, arrs, tf, W, H)
    assert n == 200
    gl.to_cog(tmp, out, f)
    with rasterio.open(out) as ds:
        a = ds.read()
        assert ds.count == 3 and ds.nodata == 0
        assert ds.descriptions[0] == "condition_class"
    for i in range(3):
        assert (a[i, rows, cols] == arrs[i]).all()
    assert ((a[0] != 0) | (a[1] != 0)).sum() == 200    # nothing written outside the pixels
    tab, nset = gl.raster_counts(out, rows, cols)
    assert nset == 200
    assert tab[1:, 1:].sum() == (arrs[0] != 0).sum()
