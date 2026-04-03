from __future__ import annotations

import numpy as np


def heteroskedastic_se(
    design: np.ndarray,
    residuals: np.ndarray,
    xpx_inverse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(design, dtype=float)
    e = np.asarray(residuals, dtype=float).reshape(-1, 1)
    n, k = x.shape
    middle = (x * (e**2)) .T @ x
    variance = (n / (n - k)) * xpx_inverse @ middle @ xpx_inverse.T
    standard_errors = np.sqrt(np.diag(variance))
    return standard_errors, variance, middle


def cluster_se(
    design: np.ndarray,
    residuals: np.ndarray,
    xpx_inverse: np.ndarray,
    groups: np.ndarray,
    k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(design, dtype=float)
    e = np.asarray(residuals, dtype=float).reshape(-1, 1)
    g = np.asarray(groups).ravel()
    n = e.shape[0]
    parameter_count = xpx_inverse.shape[0] if k is None else k
    middle = np.zeros((x.shape[1], x.shape[1]))
    for group in np.unique(g):
        mask = g == group
        score = x[mask, :].T @ e[mask, :]
        middle += score @ score.T
    group_count = np.unique(g).size
    variance = ((n - 1) / (n - parameter_count)) * (group_count / (group_count - 1)) * xpx_inverse @ middle @ xpx_inverse.T
    standard_errors = np.sqrt(np.diag(variance))
    return standard_errors, variance, middle


def autocorrelation(series: np.ndarray, lags: int | None = None) -> np.ndarray:
    values = np.asarray(series, dtype=float).ravel()
    n = values.size
    if lags is None:
        lags = int(np.ceil(10 * np.log10(n)))
    result = np.zeros(lags)
    for offset in range(lags):
        lead = values[offset:]
        lagged = values[: n - offset]
        result[offset] = np.corrcoef(lagged, lead)[0, 1]
    return result
