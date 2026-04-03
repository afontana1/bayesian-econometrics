"""Random-draw helpers used by the Gibbs samplers."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from factor_models.types import Array

_STANDARD_NORMAL = NormalDist()


def draw_multivariate_normal(mean: Array, covariance: Array, rng: np.random.Generator) -> Array:
    """Draw one multivariate normal vector, allowing semi-definite covariance."""

    covariance = np.asarray(covariance, dtype=float)
    covariance = (covariance + covariance.T) / 2.0
    min_eigenvalue = np.min(np.linalg.eigvalsh(covariance))
    if min_eigenvalue < 0.0:
        covariance = covariance + np.eye(covariance.shape[0]) * (abs(min_eigenvalue) + 1e-10)
    return rng.multivariate_normal(np.asarray(mean), covariance, method="svd")


def draw_left_truncated_normal(
    mean: float,
    variance: float,
    left: float,
    rng: np.random.Generator,
) -> float:
    """Draw from a left-truncated normal distribution."""

    scale = np.sqrt(variance)
    lower_prob = _STANDARD_NORMAL.cdf((left - mean) / scale)
    upper_prob = _STANDARD_NORMAL.cdf(5.0)
    u = rng.uniform(lower_prob, upper_prob)
    return float(mean + _STANDARD_NORMAL.inv_cdf(u) * scale)


def draw_inverse_wishart(scale: Array, degrees_of_freedom: int, rng: np.random.Generator) -> Array:
    """Draw from an inverse Wishart distribution via a Wishart draw."""

    scale = np.asarray(scale, dtype=float)
    chol_scale = np.linalg.cholesky(np.linalg.inv(scale)).T
    gaussian = rng.standard_normal((degrees_of_freedom, scale.shape[0])) @ chol_scale
    wishart_draw = gaussian.T @ gaussian
    return np.linalg.inv(wishart_draw)
