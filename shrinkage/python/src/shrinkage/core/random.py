"""Shared random-draw utilities.

These helpers centralize the probability draws reused across the ported
MATLAB models so the sampling logic lives in one place instead of being
repeated in each estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RNG:
    """Small wrapper for constructing a reproducible NumPy generator."""

    seed: int | None = None

    def create(self) -> np.random.Generator:
        """Return a NumPy random generator configured with ``seed``."""
        return np.random.default_rng(self.seed)


def draw_normal(mean: np.ndarray, covariance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw from a multivariate Gaussian using a Cholesky factorization."""
    chol = np.linalg.cholesky(covariance)
    return np.asarray(mean, dtype=float) + chol @ rng.standard_normal(size=len(mean))


def draw_gamma(shape: float, rate: float, rng: np.random.Generator) -> float:
    """Draw from a Gamma distribution parameterized by shape and rate."""
    return float(rng.gamma(shape=shape, scale=1.0 / rate))


def draw_inverse_gamma(shape: float, rate: float, rng: np.random.Generator) -> float:
    """Draw from an inverse-Gamma distribution via the reciprocal Gamma draw."""
    return 1.0 / draw_gamma(shape=shape, rate=rate, rng=rng)


def draw_inverse_gaussian(mu: float, lam: float, rng: np.random.Generator) -> float:
    """Draw a single inverse-Gaussian variate.

    This mirrors the Devroye-style construction used in the original MATLAB
    implementation for the Bayesian lasso local-scale updates.
    """
    v = rng.standard_normal()
    y = v * v
    x = (
        mu
        + ((mu * mu) * y) / (2.0 * lam)
        - (mu / (2.0 * lam)) * math.sqrt((4.0 * mu * lam * y) + ((mu * mu) * (y * y)))
    )
    u = rng.random()
    return float(x if u <= (mu / (mu + x)) else (mu * mu) / x)


def draw_inverse_gaussian_vector(
    mu: np.ndarray, lam: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Vectorized convenience wrapper over :func:`draw_inverse_gaussian`."""
    draws = np.empty_like(mu, dtype=float)
    for i in range(len(mu)):
        draws[i] = draw_inverse_gaussian(float(mu[i]), float(lam[i]), rng)
    return draws
