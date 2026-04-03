"""Frequentist HDTE procedures consolidated into reusable functions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.regression import lasso_path, ols_fit


@dataclass(slots=True)
class NaiveOutcomeLassoResult:
    """Result bundle for the naive-outcome-lasso workflow.

    Attributes
    ----------
    beta_naive:
        Coefficients from the penalized outcome regression.
    beta_postselect:
        OLS coefficients from the post-lasso refit on selected controls.
    selected:
        Boolean mask indicating which controls were retained by the lasso.
    """

    beta_naive: np.ndarray
    beta_postselect: np.ndarray
    selected: np.ndarray


def _cross_validated_lasso(
    x: np.ndarray,
    y: np.ndarray,
    penalty_weights: np.ndarray,
    lambdas: np.ndarray,
    folds: int = 10,
) -> np.ndarray:
    """Select a weighted-lasso solution by K-fold prediction error.

    Parameters
    ----------
    x:
        Design matrix excluding the intercept.
    y:
        Response vector.
    penalty_weights:
        Variable-specific penalty weights.
    lambdas:
        Penalty grid to evaluate.
    folds:
        Number of cross-validation folds.

    Returns
    -------
    np.ndarray
        Coefficient vector for the best-performing penalty value.
    """
    n = len(y)
    fold_ids = np.arange(n) % folds
    mse = np.zeros(len(lambdas), dtype=float)

    for fold in range(folds):
        train = fold_ids != fold
        test = ~train
        path = lasso_path(x[train], y[train], penalty_weights, lambdas, fit_intercept=True)
        x_test = np.column_stack([np.ones(np.sum(test)), x[test]])
        for i, beta in enumerate(path):
            err = y[test] - x_test @ beta
            mse[i] += float(np.mean(err * err))
    full_path = lasso_path(x, y, penalty_weights, lambdas, fit_intercept=True)
    return full_path[int(np.argmin(mse))]


def naive_outcome_lasso(
    y: np.ndarray,
    x: np.ndarray,
    treatment: np.ndarray,
    lambdas: np.ndarray | None = None,
    folds: int = 10,
) -> NaiveOutcomeLassoResult:
    """Estimate the naive outcome lasso and its post-lasso refit.

    The treatment variable is included in the regression without penalty
    while the controls are penalized.

    Parameters
    ----------
    y:
        Outcome vector.
    x:
        Control matrix.
    treatment:
        Treatment vector that remains unpenalized.
    lambdas:
        Optional lasso penalty grid. If omitted, a default log-spaced grid
        is used.
    folds:
        Number of cross-validation folds used to select the penalty level.

    Returns
    -------
    NaiveOutcomeLassoResult
        Penalized coefficients, post-lasso coefficients, and a selection
        mask over controls.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    x = np.asarray(x, dtype=float)
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    design = np.column_stack([treatment, x])
    penalty_weights = np.concatenate([[0.0], np.ones(x.shape[1])])
    lambdas = np.logspace(-3, 1, 40) if lambdas is None else np.asarray(lambdas, dtype=float)
    beta_naive = _cross_validated_lasso(design, y, penalty_weights, lambdas, folds=folds)
    selected = beta_naive[2:] != 0.0
    post_design = np.column_stack([np.ones(len(y)), treatment, x[:, selected]])
    beta_post = ols_fit(post_design, y).beta
    return NaiveOutcomeLassoResult(beta_naive=beta_naive, beta_postselect=beta_post, selected=selected)


def double_post_selection(
    y: np.ndarray,
    x: np.ndarray,
    treatment: np.ndarray,
    lambdas: np.ndarray | None = None,
    folds: int = 10,
) -> tuple[np.ndarray, float]:
    """Run the Belloni-style double post-selection workflow.

    Two lasso models are fit:

    - outcome on controls
    - treatment on controls

    The union of the selected controls is then used in a final OLS treatment
    effect regression.

    Parameters
    ----------
    y:
        Outcome vector.
    x:
        Control matrix.
    treatment:
        Treatment vector.
    lambdas:
        Optional lasso penalty grid. If omitted, a default log-spaced grid
        is used.
    folds:
        Number of cross-validation folds.

    Returns
    -------
    tuple[np.ndarray, float]
        Final OLS coefficient vector and the standard error of the treatment
        coefficient.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    x = np.asarray(x, dtype=float)
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    lambdas = np.logspace(-3, 1, 40) if lambdas is None else np.asarray(lambdas, dtype=float)
    weights = np.ones(x.shape[1], dtype=float)

    beta_y = _cross_validated_lasso(x, y, weights, lambdas, folds=folds)
    beta_t = _cross_validated_lasso(x, treatment, weights, lambdas, folds=folds)
    selected = (beta_y[1:] != 0.0) | (beta_t[1:] != 0.0)

    design = np.column_stack([np.ones(len(y)), treatment, x[:, selected]])
    res = ols_fit(design, y)
    return res.beta, float(res.stderr[1])
