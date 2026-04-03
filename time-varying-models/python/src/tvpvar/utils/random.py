"""Random sampling helpers implemented without a SciPy dependency."""

from __future__ import annotations

import math

import numpy as np


def stabilized_cholesky(matrix: np.ndarray, jitter: float = 1e-10, max_tries: int = 8) -> np.ndarray:
    """Compute a Cholesky factor, adding diagonal jitter when needed."""

    eye = np.eye(matrix.shape[0], dtype=float)
    attempt = matrix.copy()
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(attempt)
        except np.linalg.LinAlgError:
            attempt = matrix + jitter * eye
            jitter *= 10.0
    raise np.linalg.LinAlgError("Matrix is not positive definite even after jitter.")


def multivariate_normal(mean: np.ndarray, covariance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw from a multivariate normal with numerically stable covariance handling."""

    mean = np.asarray(mean, dtype=float).reshape(-1)
    chol = stabilized_cholesky(np.asarray(covariance, dtype=float))
    return mean + chol @ rng.standard_normal(mean.size)


def wishart(df: float, scale: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample from a Wishart distribution using Bartlett decomposition."""

    scale = np.asarray(scale, dtype=float)
    dim = scale.shape[0]
    chol = stabilized_cholesky(scale)
    a = np.zeros((dim, dim), dtype=float)
    for i in range(dim):
        a[i, i] = math.sqrt(rng.chisquare(df - i))
        for j in range(i):
            a[i, j] = rng.standard_normal()
    lower = chol @ a
    return lower @ lower.T


def inverse_wishart(df: float, scale: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample from an inverse-Wishart distribution."""

    inv_scale = np.linalg.inv(np.asarray(scale, dtype=float))
    w = wishart(df, inv_scale, rng)
    return np.linalg.inv(w)


def normal_pdf(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Evaluate a Gaussian density pointwise."""

    z = (x - mean) / std
    return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * std)
