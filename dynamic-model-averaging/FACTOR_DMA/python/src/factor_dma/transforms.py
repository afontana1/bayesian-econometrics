"""MATLAB-compatible preprocessing and transformation utilities."""

from __future__ import annotations

import numpy as np


def extract_factors(data: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract principal-component factors as in ``extract.m``."""

    t, n = data.shape
    xx = data.T @ data
    evals, evecs = np.linalg.eigh(xx)
    index = np.argsort(evals)[::-1]
    evc = evecs[:, index]
    lam = np.sqrt(n) * evc[:, :k]
    fac = data @ lam / n
    return fac, lam


def mlag2(x: np.ndarray, p: int) -> np.ndarray:
    """Create a stacked lag matrix matching the MATLAB ``mlag2`` behavior."""

    t_raw, n = x.shape
    xlag = np.zeros((t_raw, n * p))
    for ii in range(1, p + 1):
        xlag[p:, (n * (ii - 1)) : n * ii] = x[p - ii : t_raw - ii, :]
    return xlag


def yfcsta(y: np.ndarray, tcode: int, nph: int) -> np.ndarray:
    """Construct direct forecast targets as in ``yfcsta.m``."""

    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.shape[0]
    yf = np.zeros(n)
    if tcode in (1, 4):
        yf[: n - nph] = y[nph:]
    elif tcode in (2, 5):
        for t in range(n - nph):
            yf[t] = np.sum(y[t + 1 : t + nph + 1])
    elif tcode in (3, 6):
        for t in range(n - nph):
            yf[t] = np.sum(np.cumsum(y[t + 1 : t + nph + 1]))
    else:
        raise ValueError("Invalid transformation code in yfcsta")
    yf = yf / nph
    if tcode in (1, 4):
        yf = yf * nph
    return yf.reshape(-1, 1)


def yfcst(x: np.ndarray, tcode: int, nph: int) -> np.ndarray:
    """Forecast-target transformation used by the benchmark scripts."""

    x = np.asarray(x, dtype=float).reshape(-1)
    small = 1.0e-06
    n = x.shape[0]
    yf = np.zeros(n)
    if tcode <= 3:
        y = x.copy()
    elif 4 <= tcode <= 6 or tcode in (16, 17):
        if np.min(x) < small:
            return np.full(n, np.nan)
        y = np.log(x)
    else:
        raise ValueError(f"Invalid transformation code in yfcst: {tcode}")
    if tcode in (1, 4):
        yf[: n - nph] = y[nph:]
    elif tcode in (2, 5):
        yf[: n - nph] = y[nph:] - y[: n - nph]
    elif tcode in (3, 6):
        yf[1 : n - nph] = (y[nph + 1 :] - y[1 : n - nph]) - nph * (y[1 : n - nph] - y[: n - nph - 1])
    elif tcode in (16, 17):
        yf[12 : n - nph] = (y[12 + nph :] - y[nph : n - 12]) - (y[12 : n - nph] - y[: n - nph - 12])
    return yf.reshape(-1, 1)


def transx(x: np.ndarray, tcode: int) -> np.ndarray:
    """Apply the original Stock-Watson style transformation codes."""

    x = np.asarray(x, dtype=float).reshape(-1)
    small = 1.0e-06
    n = x.shape[0]
    y = np.zeros(n)
    if tcode == 1:
        y = x
    elif tcode == 2:
        y[1:] = x[1:] - x[:-1]
    elif tcode == 3:
        y[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
    elif tcode == 4:
        if np.min(x) < small:
            return np.full(n, np.nan)
        y = np.log(x)
    elif tcode == 5:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[1:] = lx[1:] - lx[:-1]
    elif tcode == 6:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[2:] = lx[2:] - 2 * lx[1:-1] + lx[:-2]
    elif tcode == 16:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[2:] = lx[2:] - 2 * lx[1:-1] + lx[:-2]
    elif tcode == 17:
        if np.min(x) < small:
            return np.full(n, np.nan)
        lx = np.log(x)
        y[13:] = lx[13:] - lx[12:-1] - lx[1:-12] + lx[:-13]
    else:
        return np.full(n, np.nan)
    return y.reshape(-1, 1)
