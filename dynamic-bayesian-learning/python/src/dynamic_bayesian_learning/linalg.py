"""Linear algebra helpers shared across filtering and prior construction."""

from __future__ import annotations

import numpy as np


def nearest_spd(matrix: np.ndarray) -> np.ndarray:
    """Project a matrix to the nearest symmetric positive-definite approximation."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Matrix must be square.")
    if matrix.shape == (1, 1):
        return np.array([[max(matrix[0, 0], np.finfo(float).eps)]], dtype=float)

    symmetrized = (matrix + matrix.T) / 2.0
    _, singular_values, right_vectors_t = np.linalg.svd(symmetrized, full_matrices=False)
    polar = right_vectors_t.T @ np.diag(singular_values) @ right_vectors_t
    candidate = (symmetrized + polar) / 2.0
    candidate = (candidate + candidate.T) / 2.0

    identity = np.eye(candidate.shape[0], dtype=float)
    k = 1
    while True:
        try:
            np.linalg.cholesky(candidate)
            return candidate
        except np.linalg.LinAlgError:
            minimum_eigenvalue = np.min(np.real(np.linalg.eigvals(candidate)))
            candidate = candidate + identity * (-minimum_eigenvalue * (k**2) + np.spacing(minimum_eigenvalue))
            k += 1


def multivariate_normal_logpdf(observation: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
    """Compute a multivariate normal log density with SPD correction."""
    residual = np.asarray(observation - mean, dtype=float)
    covariance = nearest_spd(covariance)
    sign, log_determinant = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise np.linalg.LinAlgError("Covariance matrix must have positive determinant.")
    solved = np.linalg.solve(covariance, residual)
    dimension = residual.shape[0]
    return float(-0.5 * (dimension * np.log(2.0 * np.pi) + log_determinant + residual.T @ solved))
