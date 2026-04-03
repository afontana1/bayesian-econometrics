from __future__ import annotations

import numpy as np


def transx(x: np.ndarray, tcode: int) -> np.ndarray:
    """Port of matlab/functions/transx.m."""
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.shape[0]
    y = np.zeros(n, dtype=float)
    small = 1.0e-40

    if tcode == 1:
        y = x.copy()
    elif tcode == 2:
        y[1:] = x[1:] - x[:-1]
    elif tcode == 3:
        y[2:] = x[2:] - 2.0 * x[1:-1] + x[:-2]
    elif tcode == 4:
        if np.min(x) < small:
            return np.full(n, np.nan)
        y = np.log(x)
    elif tcode == 5:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[1:] = lx[1:] - lx[:-1]
    elif tcode == 6 or tcode == 16:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[2:] = lx[2:] - 2.0 * lx[1:-1] + lx[:-2]
    elif tcode == 17:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[13:] = lx[13:] - lx[12:-1] - lx[1:-12] + lx[:-13]
    else:
        raise ValueError(f"Unsupported transformation code: {tcode}")
    return y


def yfcsta(y: np.ndarray, tcode: int, nph: int) -> np.ndarray:
    """Port of matlab/functions/yfcsta.m."""
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.shape[0]
    yf = np.zeros(n, dtype=float)

    if tcode in (1, 4):
        yf[: n - nph] = y[nph:]
    elif tcode in (2, 5):
        for t in range(n - nph):
            yf[t] = np.sum(y[t + 1 : t + nph + 1])
    elif tcode in (3, 6):
        for t in range(n - nph):
            yf[t] = np.sum(np.cumsum(y[t + 1 : t + nph + 1]))
    else:
        raise ValueError(f"Invalid transformation code in yfcsta: {tcode}")

    yf = yf / nph
    if tcode in (1, 4):
        yf = yf * nph
    return yf


def mlag2(x: np.ndarray, p: int) -> np.ndarray:
    """Port of matlab/functions/mlag2.m."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    t_raw, n = x.shape
    if p <= 0:
        return np.zeros((t_raw, 0), dtype=float)

    xlag = np.zeros((t_raw, n * p), dtype=float)
    for ii in range(1, p + 1):
        xlag[p:, n * (ii - 1) : n * ii] = x[p - ii : t_raw - ii, :]
    return xlag


def apply_stationarity_transform(series: np.ndarray, tcode: int) -> np.ndarray:
    """Replicates the scaling rules from quantile_regression.m."""
    if tcode == 5:
        return 400.0 * transx(series, tcode)
    if tcode in (2, 4):
        return 4.0 * transx(series, tcode)
    return np.asarray(series, dtype=float).reshape(-1)
