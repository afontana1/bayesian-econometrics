"""Reusable low-level sampling helpers used by multiple algorithms."""

from __future__ import annotations

import numpy as np

from .math_utils import safe_clip_probabilities


def sample_inverse_gamma(rng: np.random.Generator, shape: float, scale: float) -> float:
    return 1.0 / rng.gamma(shape=shape, scale=1.0 / scale)


def bernoulli_mv_sample(rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
    """Sample a vector of Bernoulli indicators from elementwise probabilities."""
    probabilities = safe_clip_probabilities(np.asarray(probabilities, dtype=float))
    return (rng.random(probabilities.shape[0]) < probabilities).astype(int)


def sample_inverse_gaussian(
    rng: np.random.Generator,
    mean: np.ndarray,
    shape: float | np.ndarray,
    max_value: float | None = None,
) -> np.ndarray:
    mean = np.asarray(mean, dtype=float)
    shape = np.asarray(shape, dtype=float)
    draws = rng.wald(mean=mean, scale=shape)
    if max_value is not None:
        draws = np.minimum(draws, max_value)
    return draws


def randn_gibbs(
    y: np.ndarray,
    x: np.ndarray,
    lambda_diag: np.ndarray,
    sigma2: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample regression coefficients from the Gaussian conditional posterior.

    Uses separate linear algebra paths for the high-dimensional and
    low-dimensional cases, following the original MATLAB implementation.
    """
    n, p = x.shape
    if p == 0:
        return np.zeros(0, dtype=float)

    lambda_diag = np.asarray(lambda_diag, dtype=float).reshape(p)

    if n <= p:
        u = rng.normal(loc=0.0, scale=np.sqrt(np.real(sigma2 * lambda_diag)))
        u_weighted = np.multiply(sigma2 * lambda_diag, x.T)
        v = x @ u + rng.normal(size=n)
        v_star = np.linalg.solve((x @ u_weighted) + np.eye(n), y - v)
        return u + u_weighted @ v_star

    gram = x.T @ x
    precision = gram + np.diag(1.0 / lambda_diag)
    chol = np.linalg.cholesky(precision)
    v = np.linalg.solve(chol, x.T @ y)
    mu = np.linalg.solve(chol.T, v)
    innovation = np.linalg.solve(chol.T, rng.normal(size=p))
    return mu + np.sqrt(sigma2) * innovation
