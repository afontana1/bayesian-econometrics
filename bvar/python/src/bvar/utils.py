"""Numerical helper functions used by multiple modules."""

from __future__ import annotations

import numpy as np


def standardize_columns(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score each column and return standardized values plus moments."""

    means = y.mean(axis=0)
    scales = y.std(axis=0, ddof=0)
    safe_scales = np.where(scales == 0.0, 1.0, scales)
    standardized = (y - means) / safe_scales
    return standardized, means, safe_scales


def lag_matrix(x: np.ndarray, lags: int) -> np.ndarray:
    """Create a dense VAR lag design matrix equivalent to MATLAB ``mlag2``."""

    t_raw, n_series = x.shape
    x_lag = np.zeros((t_raw, n_series * lags), dtype=float)
    for lag in range(1, lags + 1):
        start = n_series * (lag - 1)
        stop = n_series * lag
        x_lag[lags:, start:stop] = x[lags - lag : t_raw - lag, :]
    return x_lag


def select_default_theta(n_series: int) -> float:
    """Mirror the original MATLAB default theta schedule."""

    if n_series < 11:
        return 0.1
    if n_series < 21:
        return 0.01
    if n_series < 51:
        return 0.001
    return 0.0001
