"""Shared matrix utilities for the SSVS VAR implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def create_lag_matrix(data: np.ndarray, lags: int, fill_value: float = 0.0) -> np.ndarray:
    """Create a block matrix of autoregressive lags."""

    if lags <= 0:
        raise ValueError("lags must be strictly positive.")

    time_points, series_count = data.shape
    lag_matrix = np.full((time_points, series_count * lags), fill_value, dtype=float)
    column_offset = 0
    for series_index in range(series_count):
        for lag in range(1, lags + 1):
            lag_matrix[lag:, column_offset + lag - 1] = data[:-lag, series_index]
        column_offset += lags
    return lag_matrix


@dataclass(frozen=True)
class DesignMatrix:
    """Container holding the final VAR regression matrices."""

    response: np.ndarray
    predictors: np.ndarray
    lag_matrix: np.ndarray
    regressor_labels: tuple[str, ...]


def build_var_design_matrix(
    data: np.ndarray,
    lags: int,
    include_constant: bool,
    exogenous: np.ndarray | None = None,
) -> DesignMatrix:
    """Build the design matrix used by the VAR regression step."""

    if data.ndim != 2:
        raise ValueError("data must be a two-dimensional array.")
    if exogenous is not None and exogenous.shape[0] != data.shape[0]:
        raise ValueError("exogenous must have the same number of rows as data.")

    total_rows, series_count = data.shape
    lag_matrix = create_lag_matrix(data, lags)
    predictor_parts = []
    labels: list[str] = []

    if include_constant:
        predictor_parts.append(np.ones((total_rows - lags, 1), dtype=float))
        labels.append("const")

    predictor_parts.append(lag_matrix[lags:, :])
    for lag in range(1, lags + 1):
        for series in range(1, series_count + 1):
            labels.append(f"y{series}_lag{lag}")

    if exogenous is not None:
        predictor_parts.append(exogenous[lags:, :].astype(float))
        for column in range(exogenous.shape[1]):
            labels.append(f"x{column + 1}")

    predictors = np.hstack(predictor_parts)
    response = data[lags:, :].astype(float)
    return DesignMatrix(response=response, predictors=predictors, lag_matrix=lag_matrix, regressor_labels=tuple(labels))


def bernoulli_draw(probability: float, rng: np.random.Generator) -> int:
    """Draw a Bernoulli indicator with success probability `probability`."""

    return int(rng.random() < probability)


def sample_normal(mean: np.ndarray, covariance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample from a multivariate Normal distribution using Cholesky factors."""

    if covariance.size == 1:
        return mean + np.sqrt(float(covariance)) * rng.standard_normal(size=mean.shape)

    cholesky = np.linalg.cholesky(covariance)
    innovation = rng.standard_normal(size=mean.shape)
    return mean + cholesky @ innovation


def vectorize_columns(matrix: np.ndarray) -> np.ndarray:
    """Vectorize a matrix using MATLAB-compatible column-major ordering."""

    return np.asarray(matrix, dtype=float).reshape(-1, order="F")


def unvectorize_columns(vector: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Undo `vectorize_columns` into a `(rows, columns)` matrix."""

    return np.asarray(vector, dtype=float).reshape((rows, columns), order="F")


def build_restriction_mask(
    regressor_count: int,
    equation_count: int,
    unrestricted_regressor_indices: Sequence[int],
) -> np.ndarray:
    """Return a boolean mask with `True` for coefficients under SSVS control."""

    mask = np.ones((regressor_count, equation_count), dtype=bool)
    for index in unrestricted_regressor_indices:
        if index >= regressor_count:
            raise ValueError("unrestricted regressor row is outside the design matrix.")
        mask[index, :] = False
    return mask
