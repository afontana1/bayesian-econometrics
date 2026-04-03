from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stats import normal_ppf, quantile


@dataclass(frozen=True)
class LassoResult:
    coefficients: np.ndarray
    selected_mask: np.ndarray


def lasso_simulate_lambda(
    design: np.ndarray,
    sigma: float,
    num_simulations: int,
    n: int,
    alpha: float,
    seed: int = 0,
) -> float:
    x = np.asarray(design, dtype=float)
    simulations = max(num_simulations, n)
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(x / np.sqrt(n), axis=0)
    values = np.zeros(simulations)
    for index in range(simulations):
        errors = sigma * rng.standard_normal(n)
        values[index] = 2.0 * np.max(np.abs((x.T @ errors) / norms))
    return quantile(values, 1.0 - alpha)


def lasso_shooting(
    design: np.ndarray,
    outcome: np.ndarray,
    penalty: float,
    loadings: np.ndarray,
    beta: np.ndarray | None = None,
    max_iter: int = 10_000,
    tolerance: float = 1e-5,
) -> np.ndarray:
    x = np.asarray(design, dtype=float)
    y = np.asarray(outcome, dtype=float).reshape(-1, 1)
    _, p = x.shape
    xx = x.T @ x
    xy = x.T @ y
    if beta is None or beta.size == 0:
        beta = np.linalg.solve(xx + np.diag(np.repeat(penalty, p)), xy)
    else:
        beta = np.asarray(beta, dtype=float).reshape(p, 1).copy()

    xx2 = 2.0 * xx
    xy2 = 2.0 * xy
    load = np.asarray(loadings, dtype=float).reshape(p, 1)
    for _ in range(max_iter):
        previous = beta.copy()
        for column in range(p):
            score = float(xx2[column, :] @ beta - xx2[column, column] * beta[column, 0] - xy2[column, 0])
            threshold = penalty * load[column, 0]
            if score > threshold:
                beta[column, 0] = (threshold - score) / xx2[column, column]
            elif score < -threshold:
                beta[column, 0] = (-threshold - score) / xx2[column, column]
            else:
                beta[column, 0] = 0.0
        if np.abs(beta - previous).sum() < tolerance:
            break
    return beta.ravel()


def _cluster_loadings(design: np.ndarray, residuals: np.ndarray, cluster_var: np.ndarray) -> np.ndarray:
    coded = np.asarray(cluster_var).ravel()
    unique_groups = np.unique(coded)
    scores = np.zeros((unique_groups.size, design.shape[1]))
    for index, group in enumerate(unique_groups):
        mask = coded == group
        scores[index, :] = (design[mask, :] * residuals[mask, :]).sum(axis=0)
    return np.sqrt((scores**2).sum(axis=0) / design.shape[0])


def feasible_post_lasso(
    outcome: np.ndarray,
    design: np.ndarray,
    *,
    verbose: bool = False,
    max_iter: int = 15,
    ups_tol: float = 1e-6,
    lambda_value: float | None = None,
    beta0: np.ndarray | None = None,
    cluster_var: np.ndarray | None = None,
) -> LassoResult:
    x = np.asarray(design, dtype=float)
    y = np.asarray(outcome, dtype=float).reshape(-1, 1)
    n, p = x.shape
    if lambda_value is None:
        lambda_value = lasso_simulate_lambda(x, 1.0, 10_000, n, 0.05)

    if beta0 is None:
        residuals = y.copy()
        if cluster_var is None:
            loadings = np.sqrt(((x * residuals) ** 2).sum(axis=0) / n)
        else:
            loadings = _cluster_loadings(x, residuals, cluster_var)
        coefficients = lasso_shooting(x, y, 0.5 * lambda_value, loadings)
    else:
        coefficients = np.asarray(beta0, dtype=float).ravel()
        residuals = y - x @ coefficients.reshape(-1, 1)
        if cluster_var is None:
            loadings = np.sqrt(((x * residuals) ** 2).sum(axis=0) / n)
        else:
            loadings = _cluster_loadings(x, residuals, cluster_var)
        coefficients = lasso_shooting(x, y, lambda_value, loadings, beta=coefficients)

    selected = np.abs(coefficients) > 0
    if selected.any():
        residuals = y - x[:, selected] @ np.linalg.lstsq(x[:, selected], y, rcond=None)[0]
    else:
        residuals = y.copy()

    previous_loadings = loadings
    iteration = 1
    while iteration < max_iter:
        if cluster_var is None:
            loadings = np.sqrt(((x * residuals) ** 2).sum(axis=0) / n)
        else:
            loadings = _cluster_loadings(x, residuals, cluster_var)
        if np.linalg.norm(previous_loadings - loadings) <= ups_tol:
            break
        coefficients = lasso_shooting(x, y, lambda_value, loadings, beta=coefficients)
        selected = np.abs(coefficients) > 0
        if selected.any():
            residuals = y - x[:, selected] @ np.linalg.lstsq(x[:, selected], y, rcond=None)[0]
        else:
            residuals = y.copy()
        previous_loadings = loadings
        iteration += 1

    if verbose:
        print(f"feasible_post_lasso iterations={iteration} selected={int(selected.sum())}")
    return LassoResult(coefficients=coefficients, selected_mask=selected)


def rule_of_thumb_lambda(n: int, p: int, gamma: float, c: float = 1.1) -> float:
    return c * 2.0 * np.sqrt(n) * normal_ppf(1.0 - gamma / (2.0 * p))
