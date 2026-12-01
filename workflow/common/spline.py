"""Monotone spline that rescales a raw DoR to a 0-1 condition index (R splinefun "monoH.FC", Fritsch-Carlson).

The spline goes through the knots (x_values, y_values), is linear beyond the end knots and is then clipped to
[0, 1]; it keeps the ranking of the raw scores. The default y_values (0, 0.101, 0.944, 1) are those of the
ClassicHCAS calibrate() function (R/calibrate.R, `.calib`). The Python result was checked against R 4.5
splinefun.

Inputs: none (the caller passes the values and the knots).
Outputs: none.
Imported by workflow/common/scorer.py (calibrate_final).
"""
import numpy as np

Y_DEFAULT = (0.0, 0.101, 0.944, 1.0)      # ClassicHCAS default y_values


def monoh_fc(x, y):
    """Knot slopes as R's splinefun(method = "monoH.FC")."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = np.diff(x), np.diff(y)
    S = dy / dx
    m = np.r_[S[0], (S[1:] + S[:-1]) / 2, S[-1]]
    for k in range(len(S)):                 # R C_monoFC_m
        if S[k] == 0:
            m[k] = m[k + 1] = 0.0
        else:
            a, b = m[k] / S[k], m[k + 1] / S[k]
            a2b3, ab23 = 2 * a + b - 3, a + 2 * b - 3
            if a2b3 > 0 and ab23 > 0 and a * (a2b3 + ab23) < a2b3 * a2b3:
                tau = 3 / np.sqrt(a * a + b * b)
                m[k], m[k + 1] = tau * a * S[k], tau * b * S[k]
    return m


def hermite(v, x, y, m):
    """Cubic Hermite through (x, y) with slopes m; linear extrapolation (splinefunH0 default)."""
    v = np.asarray(v, float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    vv = v[ok]
    i = np.clip(np.searchsorted(x, vv, side="right") - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    t = (vv - x[i]) / h
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    r = h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1]
    lo, hi = vv < x[0], vv > x[-1]
    r[lo] = y[0] + m[0] * (vv[lo] - x[0])
    r[hi] = y[-1] + m[-1] * (vv[hi] - x[-1])
    out[ok] = r
    return out


def calibrate(v, x_values, y_values=Y_DEFAULT, clip=True):
    m = monoh_fc(x_values, y_values)
    out = hermite(v, x_values, y_values, m)
    return np.clip(out, 0, 1) if clip else out
