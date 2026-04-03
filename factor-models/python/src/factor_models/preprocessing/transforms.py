"""Data transformation and factor-extraction helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factor_models.types import Array, FAVARDataSet
from factor_models.utils.linalg import ols_via_svd


@dataclass(slots=True)
class PrincipalComponentResult:
    """Principal component factors and their normalized loadings."""

    factors: Array
    loadings: Array


@dataclass(slots=True)
class PreparedFAVARData:
    """Preprocessed macro data ready for FAVAR estimation."""

    x: Array
    y: Array
    year_labels: Array
    names_xy: list[str]
    standard_deviations: Array
    slow_codes: Array
    transformation_codes: Array


def principal_components(data: Array, n_factors: int) -> PrincipalComponentResult:
    """Extract the first ``n_factors`` principal components."""

    _, n_series = data.shape
    eigvals, eigvecs = np.linalg.eigh(data.T @ data)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    loadings = np.sqrt(n_series) * eigvecs[:, :n_factors]
    factors = data @ loadings / n_series
    return PrincipalComponentResult(factors=factors, loadings=loadings)


def one_sided_hp_detrend(y: Array, q: float) -> tuple[Array, Array]:
    """Return one-sided HP-style cycle and trend components."""

    vague = 1e4
    transition = np.array([[2.0, -1.0], [1.0, 0.0]])
    state = np.zeros(2)
    covariance = vague * np.ones((2, 2))
    covariance[0, 0] = vague + q
    trend = np.zeros_like(y, dtype=float)

    for idx, value in enumerate(y):
        state = transition @ state
        covariance = transition @ covariance @ transition.T
        covariance[0, 0] += q
        if not np.isnan(value):
            innovation_variance = covariance[0, 0] + 1.0
            innovation = value - state[0]
            kalman_gain = covariance[:, 0] / innovation_variance
            state = state + kalman_gain * innovation
            covariance = covariance - np.outer(kalman_gain, covariance[0, :])
        trend[idx] = state[0]

    return y - trend, trend


def transform_series(series: Array, transformation_code: int) -> Array:
    """Apply Stock-Watson style stationarity transforms to one series."""

    transformed = np.zeros_like(series, dtype=float)
    small = 1.0e-6
    relvar_monthly = 0.00000075
    relvar_quarterly = 0.000625

    if transformation_code == 1:
        return series.astype(float, copy=True)
    if transformation_code == 2:
        transformed[1:] = np.diff(series)
        return transformed
    if transformation_code == 3:
        transformed[2:] = np.diff(series, n=2)
        return transformed

    if transformation_code in {4, 5, 6, 7, 8, 16, 17}:
        if np.min(series) < small:
            return np.full_like(series, np.nan, dtype=float)
        logged = np.log(series)

        if transformation_code == 4:
            return logged
        if transformation_code == 5:
            transformed[1:] = np.diff(logged)
            return transformed
        if transformation_code in {6, 16}:
            transformed[2:] = np.diff(logged, n=2)
            return transformed
        if transformation_code == 7:
            cycle, _ = one_sided_hp_detrend(logged, relvar_monthly)
            return cycle
        if transformation_code == 8:
            cycle, _ = one_sided_hp_detrend(logged, relvar_quarterly)
            return cycle
        if transformation_code == 17:
            transformed[13:] = logged[13:] - logged[12:-1] - logged[1:-12] + logged[:-13]
            return transformed

    return np.full_like(series, np.nan, dtype=float)


def rotate_factors_for_favar(factors: Array, fast_block: Array, slow_block: Array) -> Array:
    """Rotate principal components for recursive policy identification."""

    design = np.column_stack([np.ones(fast_block.shape[0]), fast_block, slow_block])
    coefficients = ols_via_svd(factors, design)
    fast_width = fast_block.shape[1]
    return factors - fast_block @ coefficients[1 : 1 + fast_width, :]


def prepare_favar_inputs(dataset: FAVARDataSet) -> PreparedFAVARData:
    """Transform the raw FAVAR dataset into stationary, demeaned arrays."""

    transformed_x = np.column_stack(
        [transform_series(dataset.xdata[:, idx], int(dataset.transformation_codes[idx])) for idx in range(dataset.xdata.shape[1])]
    )
    transformed_x = transformed_x[2:, :]
    y = dataset.ydata[2:, :]
    year_labels = dataset.year_labels[2:]

    transformed_x = transformed_x - transformed_x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    standard_deviations = np.concatenate([dataset.xdata.std(axis=0), np.ones(y.shape[1])])

    return PreparedFAVARData(
        x=transformed_x,
        y=y,
        year_labels=year_labels,
        names_xy=[*dataset.x_names, "Inflation", "Unemployment", "Fed_funds"],
        standard_deviations=standard_deviations,
        slow_codes=dataset.slow_codes,
        transformation_codes=dataset.transformation_codes,
    )
