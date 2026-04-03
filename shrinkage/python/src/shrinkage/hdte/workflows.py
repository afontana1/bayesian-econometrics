"""Analyst-facing HDTE workflows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .frequentist import double_post_selection, naive_outcome_lasso
from .simulation import HDTESimulationConfig, generate_hdte_data


@dataclass(slots=True)
class HDTEWorkflowResult:
    """Structured result object for the combined HDTE comparison workflow.

    Attributes
    ----------
    treatment_effects:
        Named point estimates for the treatment effect across methods.
    intervals:
        Confidence or uncertainty intervals produced by the workflow.
    selected_predictors:
        Named boolean masks showing which predictors each method retained.
    raw:
        Additional intermediate arrays and scalars produced during the run.
    """

    treatment_effects: dict[str, float]
    intervals: dict[str, tuple[float, float]]
    selected_predictors: dict[str, np.ndarray]
    raw: dict[str, np.ndarray | float]


def run_hdte_comparison(
    config: HDTESimulationConfig,
    lambdas: np.ndarray | None = None,
    folds: int = 10,
) -> HDTEWorkflowResult:
    """Run the core frequentist HDTE comparison on simulated data.

    Parameters
    ----------
    config:
        Simulation settings for the synthetic treatment-effect design.
    lambdas:
        Optional penalty grid passed to the lasso-based methods.
    folds:
        Number of cross-validation folds for lasso tuning.

    Returns
    -------
    HDTEWorkflowResult
        Structured results for the simulated comparison exercise.
    """
    y, treatment, x, _ = generate_hdte_data(config)

    naive = naive_outcome_lasso(y, x, treatment, lambdas=lambdas, folds=folds)
    beta_dps, se_dps = double_post_selection(y, x, treatment, lambdas=lambdas, folds=folds)

    return HDTEWorkflowResult(
        treatment_effects={
            "naive_lasso": float(naive.beta_naive[1]),
            "post_lasso": float(naive.beta_postselect[1]),
            "double_post_selection": float(beta_dps[1]),
        },
        intervals={
            "double_post_selection": (
                float(beta_dps[1] - 1.96 * se_dps),
                float(beta_dps[1] + 1.96 * se_dps),
            )
        },
        selected_predictors={
            "naive_lasso": naive.selected,
            "double_post_selection": np.abs(beta_dps[2:]) > 0.0,
        },
        raw={
            "beta_naive": naive.beta_naive,
            "beta_postselect": naive.beta_postselect,
            "beta_double_post_selection": beta_dps,
            "se_double_post_selection": se_dps,
        },
    )
