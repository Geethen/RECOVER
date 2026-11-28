"""ClassicHCAS calibrate(): monotone Hermite spline through (x_values, y_values) knots, R's
splinefun(method = "monoH.FC") (Fritsch-Carlson), linear beyond the end knots, then clipped to [0, 1]
(ClassicHCAS R/calibrate.R `.calib`). Checked against R 4.5 splinefun in 36_hcas_calibration.py."""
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
