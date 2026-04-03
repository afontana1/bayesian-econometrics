from __future__ import annotations

"""Time-series transformations used by the MATLAB implementation."""

import numpy as np


def transx(x: np.ndarray, tcode: int) -> np.ndarray:
    """Apply the Stock-Watson style transformation code used in the data files."""

    small = 1.0e-06
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.shape[0]
    y = np.zeros(n, dtype=float)

    if tcode == 1:
        y = x.copy()
    elif tcode == 2:
        y[1:] = x[1:] - x[:-1]
    elif tcode == 3:
        y[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
    elif tcode in (4, 5, 6, 16, 17):
        if np.min(x) < small:
            return np.full(n, np.nan, dtype=float)
        log_x = np.log(x)
        if tcode == 4:
            y = log_x
        elif tcode == 5:
            y[1:] = log_x[1:] - log_x[:-1]
        elif tcode in (6, 16):
            y[2:] = log_x[2:] - 2 * log_x[1:-1] + log_x[:-2]
        elif tcode == 17:
            y[13:] = log_x[13:] - log_x[12:-1] - log_x[1:-12] + log_x[:-13]
    else:
        return np.full(n, np.nan, dtype=float)

    return y


def yfcst(x: np.ndarray, tcode: int, nph: int) -> np.ndarray:
    """Create the shifted forecast target used for direct multi-step forecasting."""

    small = 1.0e-06
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.shape[0]
    yf = np.zeros(n, dtype=float)

    if tcode <= 3:
        y = x.copy()
    elif 4 <= tcode <= 6 or tcode in (16, 17):
        if np.min(x) < small:
            return np.full(n, np.nan, dtype=float)
        y = np.log(x)
    else:
        raise ValueError(f"Invalid transformation code in yfcst: {tcode}")

    if tcode in (1, 4):
        yf[: n - nph] = y[nph:]
    elif tcode in (2, 5):
        yf[: n - nph] = y[nph:] - y[: n - nph]
    elif tcode in (3, 6):
        yf[1 : n - nph] = (y[1 + nph :] - y[1 : n - nph]) - nph * (y[1 : n - nph] - y[: n - nph - 1])
    elif tcode in (16, 17):
        yf[12 : n - nph] = (y[12 + nph :] - y[nph : n - 12]) - (y[12 : n - nph] - y[: n - nph - 12])

    return yf


def mlag2(x: np.ndarray, p: int) -> np.ndarray:
    """Create a matrix of lags matching the MATLAB `mlag2` helper."""

    x = np.asarray(x, dtype=float)
    t_raw, n = x.shape
    xlag = np.zeros((t_raw, n * p), dtype=float)
    for ii in range(1, p + 1):
        start = n * (ii - 1)
        stop = n * ii
        xlag[p:, start:stop] = x[p - ii : t_raw - ii, :]
    return xlag
