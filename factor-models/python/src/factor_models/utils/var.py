"""VAR estimation and impulse-response helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factor_models.types import Array
from factor_models.utils.linalg import lag_cube, ols_via_svd


@dataclass(slots=True)
class VARFit:
    """OLS fit for a vector autoregression."""

    coefficients_by_equation: Array
    exogenous_coefficients: Array | None
    residuals: Array
    covariance: Array
    xtx_inverse: Array


def estimate_var(y: Array, n_lags: int, x: Array | None = None) -> VARFit:
    """Estimate a VAR by OLS using the original MATLAB output convention."""

    n_obs, n_endogenous = y.shape
    lagged = lag_cube(y, n_lags).reshape(n_obs, -1)
    design = lagged if x is None else np.column_stack([lagged, x])
    design = design[n_lags:, :]
    response = y[n_lags:, :]

    coefficients = ols_via_svd(response, design)
    residuals = response - design @ coefficients
    covariance = residuals.T @ residuals / (n_obs - n_lags)
    _, singular_values, vt = np.linalg.svd(design, full_matrices=False)
    xtx_inverse = vt.T @ np.diag(1.0 / singular_values**2) @ vt

    endogenous = coefficients[: n_endogenous * n_lags, :]
    endogenous = endogenous.reshape(n_endogenous, n_lags, n_endogenous)
    endogenous = np.transpose(endogenous, (2, 0, 1))
    exogenous = None if x is None else coefficients[n_endogenous * n_lags :, :].T

    return VARFit(endogenous, exogenous, residuals, covariance, xtx_inverse)


def impulse_responses(coefficients: Array, shock_matrix: Array, horizon: int) -> Array:
    """Compute orthogonalized impulse responses for a VAR."""

    n_equations, _, n_lags = coefficients.shape
    responses = np.zeros((n_equations, n_equations, horizon), dtype=float)
    responses[:, :, 0] = shock_matrix.T
    for step in range(1, horizon):
        for lag in range(1, min(n_lags, step) + 1):
            responses[:, :, step] += coefficients[:, :, lag - 1] @ responses[:, :, step - lag]
    return responses
