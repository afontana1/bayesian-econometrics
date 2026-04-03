"""Time-series transformation helpers consolidated from the MATLAB code.

The original repository duplicated these utilities across multiple folders.
They are centralized here so forecasting, TVP, and shrinkage workflows share
one consistent implementation of transformation codes and lag construction.
"""

from __future__ import annotations

import numpy as np


SMALL = 1.0e-6


def standardize(x: np.ndarray) -> np.ndarray:
    """Column-standardize an array to mean zero and variance one."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, ddof=0, keepdims=True)
    std = np.where(std == 0.0, 1.0, std)
    return (x - mean) / std


def mlag2(x: np.ndarray, p: int) -> np.ndarray:
    """Construct ``p`` stacked lags for a ``T x N`` matrix."""
    x = np.asarray(x, dtype=float)
    t_raw, n = x.shape
    out = np.zeros((t_raw, n * p), dtype=float)
    for lag in range(1, p + 1):
        out[p:, (n * (lag - 1)) : n * lag] = x[p - lag : t_raw - lag, :]
    return out


def transx(x: np.ndarray, tcode: int) -> np.ndarray:
    """Apply the repository's Stock-Watson-style transformation codes.

    Parameters
    ----------
    x:
        Raw univariate time series.
    tcode:
        Transformation code from the original MATLAB forecasting utilities.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.shape[0]
    y = np.zeros(n, dtype=float)

    if tcode == 1:
        return x.copy()
    if tcode == 2:
        y[1:] = x[1:] - x[:-1]
        return y
    if tcode == 3:
        y[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
        return y
    if tcode in {4, 5, 6, 16, 17}:
        if np.min(x) < SMALL:
            return np.full(n, np.nan)
        x = np.log(x)
        if tcode == 4:
            return x
        if tcode == 5:
            y[1:] = x[1:] - x[:-1]
            return y
        if tcode in {6, 16}:
            y[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
            return y
        if tcode == 17:
            y[13:] = x[13:] - x[12:-1] - x[1:-12] + x[:-13]
            return y
    raise ValueError(f"Unsupported transformation code: {tcode}")


def yfcst(x: np.ndarray, tcode: int, horizon: int) -> np.ndarray:
    """Construct the horizon-shifted target series used in forecasting setups."""
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.shape[0]
    yf = np.zeros(n, dtype=float)

    if tcode <= 3:
        y = x.copy()
    elif 4 <= tcode <= 6 or tcode in {16, 17}:
        if np.min(x) < SMALL:
            return np.full(n, np.nan)
        y = np.log(x)
    else:
        raise ValueError(f"Invalid transformation code: {tcode}")

    if tcode in {1, 4}:
        yf[: n - horizon] = y[horizon:]
    elif tcode in {2, 5}:
        yf[: n - horizon] = y[horizon:] - y[: n - horizon]
    elif tcode in {3, 6}:
        yf[1 : n - horizon] = (y[1 + horizon :] - y[1 : n - horizon]) - horizon * (
            y[1 : n - horizon] - y[: n - horizon - 1]
        )
    elif tcode in {16, 17}:
        yf[12 : n - horizon] = (y[12 + horizon :] - y[horizon : n - 12]) - (
            y[12 : n - horizon] - y[: n - horizon - 12]
        )
    return yf
