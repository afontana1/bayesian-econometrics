"""Simulation helpers for synthetic VAR experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import create_lag_matrix


@dataclass(frozen=True)
class VARSimulationSpec:
    """Specification for simulating a VAR process."""

    n_obs: int
    n_series: int
    lags: int
    phi: np.ndarray
    psi: np.ndarray
    include_constant: bool = False
    initial_values: np.ndarray | None = None


def simulate_var(spec: VARSimulationSpec, random_seed: int | None = None) -> np.ndarray:
    """Simulate a VAR process using the same conventions as the MATLAB code."""

    rng = np.random.default_rng(random_seed)
    covariance = np.linalg.inv(spec.psi @ spec.psi.T)

    if spec.initial_values is None:
        data = np.vstack(
            [
                rng.random((spec.lags, spec.n_series)),
                np.zeros((spec.n_obs - spec.lags, spec.n_series), dtype=float),
            ]
        )
    else:
        if spec.initial_values.shape != (spec.lags, spec.n_series):
            raise ValueError("initial_values must have shape (lags, n_series).")
        data = np.vstack(
            [np.asarray(spec.initial_values, dtype=float), np.zeros((spec.n_obs - spec.lags, spec.n_series))]
        )

    for row in range(spec.lags, spec.n_obs):
        lag_matrix = create_lag_matrix(data, spec.lags)
        regressor = lag_matrix[row, :]
        if spec.include_constant:
            regressor = np.concatenate(([1.0], regressor))
        shock = rng.multivariate_normal(mean=np.zeros(spec.n_series), cov=covariance)
        data[row, :] = regressor @ spec.phi + shock
    return data


def george_sun_ni_example_data(random_seed: int | None = None) -> np.ndarray:
    """Replicate the default data generating process used by the MATLAB demos."""

    phi = np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [0.9, 0, 0, 0, 0, 0],
            [0, 0.9, 0, 0, 0, 0],
            [0, 0, 0.9, 0, 0, 0],
            [0, 0, 0, 0.9, 0, 0],
            [0, 0, 0, 0, 0.9, 0],
            [0, 0, 0, 0, 0, 0.9],
        ],
        dtype=float,
    )
    psi = np.array(
        [
            [1, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ],
        dtype=float,
    )
    spec = VARSimulationSpec(
        n_obs=1000,
        n_series=6,
        lags=1,
        phi=phi,
        psi=psi,
        include_constant=True,
    )
    return simulate_var(spec, random_seed=random_seed)
