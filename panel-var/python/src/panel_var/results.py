from __future__ import annotations

"""Result objects returned by estimators, forecasters, and experiments."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class EstimationDiagnostics:
    """Container for estimator-specific diagnostics and metadata."""

    metadata: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(slots=True)
class EstimationResult:
    """Posterior summary returned by a panel-VAR estimator.

    Attributes:
        coefficient_draws: Posterior draws of the stacked VAR coefficient vector.
        sigma_draws: Posterior draws of covariance matrices when available.
        posterior_mean: Mean of the retained coefficient draws.
        sigma_ols: OLS covariance estimate used as a baseline or forecast input.
        diagnostics: Free-form metadata describing the fit.
    """

    coefficient_draws: np.ndarray
    sigma_draws: np.ndarray | None
    posterior_mean: np.ndarray
    sigma_ols: np.ndarray
    diagnostics: EstimationDiagnostics = field(default_factory=EstimationDiagnostics)


@dataclass(slots=True)
class ForecastResult:
    """Predictive simulations and their posterior mean."""

    predictive_draws: np.ndarray
    predictive_mean: np.ndarray


@dataclass(slots=True)
class MonteCarloSummary:
    """Aggregate accuracy metrics collected from Monte Carlo replications."""

    mad: dict[str, list[float]]
    msd: dict[str, list[float]]
    trace_ratio: dict[str, list[float]]


@dataclass(slots=True)
class RollingForecastSummary:
    """Aggregate rolling forecast metrics for multiple estimators."""

    msfe: dict[str, np.ndarray]
    predictive_likelihood: dict[str, np.ndarray]
