"""Forecast evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde


def forecast_statistics(
    actual: np.ndarray,
    forecast_draws: np.ndarray,
    series_to_evaluate: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """Compute MSFE and predictive likelihoods for forecast draws."""

    horizon = actual.shape[0]
    evaluated = tuple(index - 1 for index in series_to_evaluate)
    ndraws = forecast_draws.shape[0]

    forecast_means = forecast_draws.mean(axis=0)
    msfe = (forecast_means[:, evaluated] - actual[:, evaluated]) ** 2
    msfe_all = (forecast_means - actual) ** 2
    pl = np.full((horizon, len(evaluated)), np.nan, dtype=float)

    if ndraws > 1:
        for horizon_index in range(horizon):
            for local_index, series_index in enumerate(evaluated):
                draws = forecast_draws[:, horizon_index, series_index]
                if np.allclose(draws.std(ddof=0), 0.0):
                    continue
                pl[horizon_index, local_index] = gaussian_kde(draws)(actual[horizon_index, series_index])[0]

    return {
        "forecast_mean": forecast_means,
        "msfe": msfe,
        "msfe_all": msfe_all,
        "predictive_likelihood": pl,
    }
