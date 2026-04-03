from __future__ import annotations

"""Data-generating processes used by experiments and smoke tests."""

import numpy as np

from .linear_algebra import stable_cholesky
from .random import resolve_rng


def simulate_panel_var(
    periods: int,
    dimension: int,
    lags: int,
    phi: np.ndarray,
    sigma: np.ndarray,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a stationary panel VAR from coefficient and covariance inputs."""
    rng = resolve_rng(seed=seed)
    y = np.zeros((periods + 100, dimension), dtype=float)
    chol = stable_cholesky(sigma)

    for t in range(lags, periods + 100):
        x = np.concatenate([y[t - lag, :] for lag in range(1, lags + 1)])
        y[t, :] = x @ phi + rng.standard_normal(dimension) @ chol

    return y[100:, :], phi


def simulate_tvp_panel_var(
    periods: int,
    dimension: int,
    lags: int,
    beta0: np.ndarray,
    sigma: np.ndarray,
    state_scale: float = 0.01,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a simple time-varying panel VAR with drifting coefficients."""
    rng = resolve_rng(seed=seed)
    coeffs = np.zeros((periods, *beta0.shape))
    coeffs[0] = beta0
    y = np.zeros((periods + lags, dimension), dtype=float)
    chol = stable_cholesky(sigma)

    for t in range(1, periods):
        coeffs[t] = coeffs[t - 1] + state_scale * rng.standard_normal(beta0.shape)

    for t in range(lags, periods + lags):
        x = np.concatenate([y[t - lag, :] for lag in range(1, lags + 1)])
        beta = coeffs[t - lags]
        y[t, :] = x @ beta + rng.standard_normal(dimension) @ chol

    return y[lags:, :], coeffs
