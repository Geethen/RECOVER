"""Compare a bench run's pix/stands tables against a baseline run. Usage: compare_outputs.py BASE NEW"""
import sys

import numpy as np
import pandas as pd

base, new = sys.argv[1], sys.argv[2]
for name, keys in (("stands", ["poly_id", "year"]), ("pix", ["poly_id", "year", "pixel_id"])):
    a = pd.read_parquet(f"{base}/{name}.parquet").sort_values(keys).reset_index(drop=True)
    b = pd.read_parquet(f"{new}/{name}.parquet").sort_values(keys).reset_index(drop=True)
    assert a.shape == b.shape and list(a.columns) == list(b.columns), (a.shape, b.shape)
    assert (a[keys].to_numpy() == b[keys].to_numpy()).all()
    print(f"{name}: {len(a):,} rows")
    for c in a.columns:
        if c in keys or not pd.api.types.is_numeric_dtype(a[c]):
            continue
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        same = np.array_equal(x, y, equal_nan=True)
        d = np.nanmax(np.abs(x - y)) if not same else 0.0
        print(f"   {c:<20} {'identical' if same else f'max|diff| {d:.2e}'}")
