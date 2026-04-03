"""Low-level linear algebra helpers."""

from __future__ import annotations

import numpy as np

from factor_models.types import Array


def ols_via_svd(y: Array, design: Array) -> Array:
    """Solve an OLS problem with a numerically stable SVD factorization."""

    u, singular_values, vt = np.linalg.svd(design, full_matrices=False)
    inv_s = np.diag(1.0 / singular_values)
    return vt.T @ inv_s @ u.T @ y


def lag_matrix(data: Array, n_lags: int, init: float = 0.0) -> Array:
    """Construct a standard 2D lag matrix."""

    n_obs, n_vars = data.shape
    result = np.full((n_obs, n_vars * n_lags), init, dtype=float)
    offset = 0
    for column in range(n_vars):
        for lag in range(1, n_lags + 1):
            result[lag:, offset + lag - 1] = data[:-lag, column]
        offset += n_lags
    return result


def lag_cube(data: Array, n_lags: int) -> Array:
    """Construct a lagged design cube used by the VAR estimator."""

    n_obs, n_vars = data.shape
    result = np.zeros((n_obs, n_vars, n_lags), dtype=float)
    for lag in range(1, n_lags + 1):
        result[lag:, :, lag - 1] = data[:-lag, :]
    return result
