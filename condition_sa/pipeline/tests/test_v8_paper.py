"""Smoke tests for the v8 paper workflow (no data, no network).

* every script that the pixi paper-* / gee-layers tasks call compiles;
* the GEE layer exporter (v8/84_gee_layers.py): class rule, integer encoding (no silent clipping), and a tiny
  synthetic multi-band COG written, read back pixel by pixel and counted block by block.
"""
import importlib.util
import py_compile
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]          # condition_sa/
V8 = ROOT / "v8"


def task_scripts():
    txt = (ROOT / "pixi.toml").read_text(encoding="utf-8")
    block = txt.split("# --- Paper reproduction", 1)[1]
    return sorted(set(re.findall(r"python (v8/[\w/]+\.py)", block)))


@pytest.mark.parametrize("script", task_scripts())
def test_paper_scripts_compile(script):
    py_compile.compile(str(ROOT / script), doraise=True)


@pytest.fixture(scope="module")
def gl():
    sys.path.insert(0, str(V8))
    spec = importlib.util.spec_from_file_location("gee_layers", V8 / "84_gee_layers.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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
