"""Regression and optimization helpers shared by multiple subdomains."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class OLSResult:
    """Container for OLS outputs used across workflows."""

    beta: np.ndarray
    residuals: np.ndarray
    sigma2: float
    stderr: np.ndarray | None = None


def ols_fit(x: np.ndarray, y: np.ndarray) -> OLSResult:
    """Estimate a linear model by OLS and return coefficients and diagnostics."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    xtx = x.T @ x
    beta = np.linalg.pinv(xtx) @ x.T @ y
    residuals = y - x @ beta
    dof = max(x.shape[0] - x.shape[1], 1)
    sigma2 = float((residuals @ residuals) / dof)
    cov = sigma2 * np.linalg.pinv(xtx)
    stderr = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return OLSResult(beta=beta, residuals=residuals, sigma2=sigma2, stderr=stderr)


def soft_threshold(value: float, lam: float) -> float:
    """Soft-threshold operator used by coordinate-descent lasso updates."""
    if value > lam:
        return value - lam
    if value < -lam:
        return value + lam
    return 0.0


def weighted_lasso_coordinate_descent(
    x: np.ndarray,
    y: np.ndarray,
    penalty_weights: np.ndarray,
    lam: float,
    fit_intercept: bool = True,
    max_iter: int = 5_000,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fit a weighted lasso model with a simple coordinate-descent routine.

    The implementation is intentionally dependency-light so the package can
    run in minimal environments without ``scikit-learn``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    weights = np.asarray(penalty_weights, dtype=float).reshape(-1)

    if fit_intercept:
        x_work = np.column_stack([np.ones(x.shape[0]), x])
        weights = np.concatenate([[0.0], weights])
    else:
        x_work = x

    beta = np.zeros(x_work.shape[1], dtype=float)
    col_sq = np.sum(x_work * x_work, axis=0)
    residual = y - x_work @ beta

    for _ in range(max_iter):
        beta_old = beta.copy()
        for j in range(x_work.shape[1]):
            residual = residual + x_work[:, j] * beta[j]
            rho = float(x_work[:, j] @ residual)
            if weights[j] == 0.0:
                beta[j] = rho / max(col_sq[j], 1e-12)
            else:
                beta[j] = soft_threshold(rho, lam * weights[j]) / max(col_sq[j], 1e-12)
            residual = residual - x_work[:, j] * beta[j]
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    return beta


def lasso_path(
    x: np.ndarray,
    y: np.ndarray,
    penalty_weights: np.ndarray,
    lambdas: np.ndarray,
    fit_intercept: bool = True,
) -> list[np.ndarray]:
    """Compute coefficient solutions over a grid of penalty values."""
    return [
        weighted_lasso_coordinate_descent(
            x=x,
            y=y,
            penalty_weights=penalty_weights,
            lam=float(lam),
            fit_intercept=fit_intercept,
        )
        for lam in lambdas
    ]
