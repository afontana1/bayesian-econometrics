from __future__ import annotations

"""Numerical helpers for probability calculations and stable matrix algebra."""

import numpy as np
from scipy import stats


def stable_inverse(matrix: np.ndarray, jitter: float = 1e-10) -> np.ndarray:
    """Invert a matrix after adding a small diagonal ridge for stability."""
    adjusted = matrix + np.eye(matrix.shape[0]) * jitter
    return np.linalg.inv(adjusted)


def stable_cholesky(matrix: np.ndarray, jitter: float = 1e-10) -> np.ndarray:
    """Return a Cholesky factor, retrying with diagonal regularization if needed."""
    adjusted = np.array(matrix, dtype=float, copy=True)
    for scale in (0.0, jitter, jitter * 10, jitter * 100):
        try:
            if scale:
                adjusted = matrix + np.eye(matrix.shape[0]) * scale
            return np.linalg.cholesky(adjusted)
        except np.linalg.LinAlgError:
            continue
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.clip(eigvals, jitter, None)
    rebuilt = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return np.linalg.cholesky(rebuilt)


def mvn_pdf(x: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
    """Evaluate a multivariate normal density with singular-covariance support."""
    x = np.atleast_1d(x)
    mean = np.atleast_1d(mean)
    covariance = np.atleast_2d(covariance)
    return float(stats.multivariate_normal.pdf(x, mean=mean, cov=covariance, allow_singular=True))


def normal_pdf(x: np.ndarray | float, mean: np.ndarray | float, scale: np.ndarray | float) -> np.ndarray:
    """Vectorized univariate Gaussian density."""
    return stats.norm.pdf(x, loc=mean, scale=scale)


def wishart_draw(scale: np.ndarray, df: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a Wishart random matrix using the MATLAB-compatible Bartlett form."""
    chol = stable_cholesky(scale).T
    draws = chol @ rng.standard_normal((scale.shape[0], df))
    return draws @ draws.T


def trace_ratio(phi: np.ndarray, alpha: np.ndarray) -> float:
    """Compute the trace-style accuracy measure used in the MATLAB study."""
    phi_vec = phi.reshape(-1, 1)
    alpha_vec = alpha.reshape(-1, 1)
    numerator = float(phi_vec.T @ alpha_vec)
    denominator = float(alpha_vec.T @ alpha_vec)
    projection = (numerator / denominator) * (alpha_vec.T @ phi_vec)
    baseline = float(phi_vec.T @ phi_vec)
    return float(projection / baseline)


def symmetric(matrix: np.ndarray) -> np.ndarray:
    """Return the symmetrized version of a square matrix."""
    return 0.5 * (matrix + matrix.T)


def gaussian_kde_density(draws: np.ndarray, value: float) -> float:
    """Estimate a point density from predictive draws via Gaussian KDE."""
    draws = np.asarray(draws, dtype=float)
    if draws.size == 1 or np.allclose(draws.var(), 0.0):
        return float(stats.norm.pdf(value, loc=float(draws.mean()), scale=max(float(draws.std()), 1e-6)))
    kde = stats.gaussian_kde(draws)
    return float(kde(value))
