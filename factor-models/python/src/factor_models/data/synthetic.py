"""Synthetic data generators mirroring the original MATLAB demos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factor_models.types import Array
from factor_models.utils.linalg import lag_matrix


@dataclass(slots=True)
class StaticFactorSyntheticData:
    """Synthetic observations and latent factors for the static model."""

    observations: Array
    latent_factors: Array
    loadings: Array
    covariance: Array


@dataclass(slots=True)
class DynamicFactorSyntheticData:
    """Synthetic observations and latent factors for the dynamic model."""

    observations: Array
    latent_factors: Array
    loadings: Array
    covariance: Array
    transition_matrix: Array
    state_covariance: Array


def generate_static_factor_data(
    *,
    n_observations: int = 100,
    n_series: int = 9,
    n_factors: int = 3,
    loadings: Array | None = None,
    covariance: Array | None = None,
    seed: int | None = None,
) -> StaticFactorSyntheticData:
    """Generate static factor-model data similar to ``bfmdgp.m``."""

    rng = np.random.default_rng(seed)
    if loadings is None:
        loadings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.45, 1.0, 0.0],
                [0.0, 0.34, 1.0],
                [0.99, 0.0, 0.0],
                [0.99, 0.0, 0.0],
                [0.0, 0.95, 0.0],
                [0.0, 0.95, 0.0],
                [0.56, 0.0, 0.90],
                [0.0, 0.0, 0.90],
            ],
            dtype=float,
        )
        n_series = loadings.shape[0]
        n_factors = loadings.shape[1]
    if covariance is None:
        covariance = np.diag([0.02, 0.19, 0.36, 0.02, 0.02, 0.19, 0.19, 0.36, 0.36])
        n_series = covariance.shape[0]

    factors = rng.standard_normal((n_observations, n_factors))
    noise = rng.multivariate_normal(np.zeros(n_series), covariance, size=n_observations)
    observations = factors @ loadings.T + noise
    return StaticFactorSyntheticData(observations, factors, loadings, covariance)


def generate_dynamic_factor_data(
    *,
    n_observations: int = 200,
    n_series: int = 9,
    n_factors: int = 3,
    loadings: Array | None = None,
    covariance: Array | None = None,
    transition_matrix: Array | None = None,
    state_covariance: Array | None = None,
    seed: int | None = None,
) -> DynamicFactorSyntheticData:
    """Generate dynamic factor-model data similar to ``dfmdgp.m``."""

    rng = np.random.default_rng(seed)
    if loadings is None:
        loadings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.99, 0.65, 0.34],
                [0.99, 0.0, 0.0],
                [0.78, 0.0, 0.54],
                [0.35, 0.85, 0.78],
                [0.0, 0.33, 0.90],
                [0.78, 0.0, 0.90],
            ],
            dtype=float,
        )
        n_series = loadings.shape[0]
        n_factors = loadings.shape[1]
    if covariance is None:
        covariance = np.diag([0.2, 0.19, 0.36, 0.2, 0.2, 0.19, 0.19, 0.36, 0.36])
        n_series = covariance.shape[0]
    if transition_matrix is None:
        transition_matrix = np.diag([0.5, 0.5, 0.5])
    if state_covariance is None:
        psi = np.array([[1.0, 0.5, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        state_covariance = np.linalg.inv(psi @ psi.T)

    factors = np.zeros((n_observations + 1, n_factors), dtype=float)
    for t in range(1, n_observations + 1):
        innovation = rng.multivariate_normal(np.zeros(n_factors), state_covariance)
        lagged = lag_matrix(factors, 1)[t, :n_factors]
        factors[t] = lagged @ transition_matrix + innovation

    factors = factors[1:]
    noise = rng.multivariate_normal(np.zeros(n_series), covariance, size=n_observations)
    observations = factors @ loadings.T + noise
    return DynamicFactorSyntheticData(
        observations,
        factors,
        loadings,
        covariance,
        transition_matrix,
        state_covariance,
    )
