"""FRED-MD transformation utilities."""

from __future__ import annotations

import numpy as np


def fred_transform(series: np.ndarray, code: int, scale_log_differences_by_100: bool = True) -> np.ndarray:
    """Apply one FRED-MD transformation code to a single series."""

    x = np.asarray(series, dtype=float)
    n_obs = x.shape[0]
    y = np.full(n_obs, np.nan, dtype=float)
    small = 1e-6

    if code == 1:
        y = x.copy()
    elif code == 2:
        y[1:] = x[1:] - x[:-1]
    elif code == 3:
        y[2:] = x[2:] - 2.0 * x[1:-1] + x[:-2]
    elif code == 4:
        if np.nanmin(x) >= small:
            y = np.log(x)
    elif code == 5:
        if np.nanmin(x) >= small:
            lx = np.log(x)
            y[1:] = lx[1:] - lx[:-1]
    elif code == 6:
        if np.nanmin(x) >= small:
            lx = np.log(x)
            y[2:] = lx[2:] - 2.0 * lx[1:-1] + lx[:-2]
    elif code == 7:
        growth = np.full(n_obs, np.nan, dtype=float)
        growth[1:] = (x[1:] - x[:-1]) / x[:-1]
        y[2:] = growth[2:] - growth[1:-1]
    else:
        raise ValueError(f"Unsupported FRED transform code: {code}")

    if scale_log_differences_by_100 and code in {5, 6}:
        y = 100.0 * y
    return y
