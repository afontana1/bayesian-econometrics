"""Construction of the stacked regression matrices used by the TVP-VAR."""

from __future__ import annotations

import numpy as np


def make_lag_matrix(values: np.ndarray, lags: int) -> np.ndarray:
    """Replicate MATLAB `mlag2` by stacking lagged copies of each series."""
    time_steps, variable_count = values.shape
    lagged = np.zeros((time_steps, variable_count * lags), dtype=float)
    for lag in range(1, lags + 1):
        lagged[lags:, variable_count * (lag - 1) : variable_count * lag] = values[lags - lag : time_steps - lag, :]
    return lagged


def create_var_rhs(lagged_y: np.ndarray, country_count: int, lags: int, original_time_steps: int) -> tuple[np.ndarray, int]:
    """Build the block design matrix for the endogenous VAR terms."""
    coefficient_count = country_count + lags * (country_count**2)
    rhs = np.zeros(((original_time_steps - lags) * country_count, coefficient_count), dtype=float)
    for row in range(original_time_steps - lags):
        design_block = np.eye(country_count, dtype=float)
        for lag in range(lags):
            lag_values = lagged_y[row, lag * country_count : (lag + 1) * country_count]
            design_block = np.hstack((design_block, np.kron(np.eye(country_count), lag_values)))
        rhs[row * country_count : (row + 1) * country_count, :] = design_block
    return rhs, coefficient_count


def create_asset_specific_rhs(
    asset_predictors: np.ndarray,
    country_count: int,
    original_time_steps: int,
    lags: int,
    predictor_groups: int,
) -> tuple[np.ndarray, int]:
    """Build regressors for country-specific exogenous predictors."""
    coefficient_count = (country_count**2) * predictor_groups
    rhs = np.zeros(((original_time_steps - lags) * country_count, coefficient_count), dtype=float)
    for row in range(original_time_steps - lags):
        values = asset_predictors[row, :]
        for equation in range(country_count):
            for predictor_group in range(predictor_groups):
                block = np.zeros(country_count**2, dtype=float)
                start = predictor_group * country_count
                block[equation * country_count : (equation + 1) * country_count] = values[start : start + country_count]
                rhs[row * country_count + equation, predictor_group * (country_count**2) : (predictor_group + 1) * (country_count**2)] = block
    return rhs, coefficient_count


def create_global_rhs(global_predictors: np.ndarray, country_count: int, original_time_steps: int, lags: int) -> tuple[np.ndarray, int]:
    """Build regressors for predictors shared across all equations."""
    predictor_count = global_predictors.shape[1]
    coefficient_count = predictor_count * country_count
    rhs = np.zeros(((original_time_steps - lags) * country_count, coefficient_count), dtype=float)
    for row in range(original_time_steps - lags):
        rhs[row * country_count : (row + 1) * country_count, :] = np.kron(np.eye(country_count), global_predictors[row, :])
    return rhs, coefficient_count
