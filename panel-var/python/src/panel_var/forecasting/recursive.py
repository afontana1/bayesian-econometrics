from __future__ import annotations

"""Predictive simulation routines for recursive panel-VAR forecasts."""

import numpy as np

from ..config import ForecastConfig, PanelVARSpec
from ..core.linear_algebra import stable_cholesky
from ..results import EstimationResult, ForecastResult


class RecursivePanelVARForecaster:
    """Generate iterated forecasts from posterior coefficient draws."""

    def __init__(self, spec: PanelVARSpec, forecast: ForecastConfig, seed: int | None = None):
        self.spec = spec
        self.forecast = forecast
        self.rng = np.random.default_rng(seed)

    def forecast_from_posterior(self, y: np.ndarray, x: np.ndarray, estimation: EstimationResult) -> ForecastResult:
        """Simulate a predictive density over a fixed forecast horizon.

        The implementation mirrors the recursive predictive simulation used by
        the MATLAB `PVARpred` routines: each posterior draw is reshaped into a
        VAR coefficient matrix and then iterated forward horizon by horizon.
        """

        nsave = estimation.coefficient_draws.shape[0]
        m = self.spec.dimension
        draws = np.zeros((nsave, self.spec.n_cross_sections, self.forecast.horizon))
        x_fore = np.concatenate((y[-1, :], x[-1, : m * (self.spec.lags - 1)]))
        chol_sigma = stable_cholesky(estimation.sigma_ols)

        for irep in range(nsave):
            a = estimation.coefficient_draws[irep, :].reshape(m * self.spec.lags, m, order="F")
            y_hat = x_fore @ a + self.rng.standard_normal(m) @ chol_sigma
            draws[irep, :, 0] = y_hat[: self.spec.n_cross_sections]
            lagged_stack = y_hat.copy()
            for horizon in range(1, self.forecast.horizon):
                if horizon <= self.spec.lags:
                    x_new = np.concatenate((lagged_stack, x_fore[: m * (self.spec.lags - horizon)]))
                else:
                    x_new = lagged_stack[: m * self.spec.lags]
                y_temp = x_new @ a + self.rng.standard_normal(m) @ chol_sigma
                draws[irep, :, horizon] = y_temp[: self.spec.n_cross_sections]
                lagged_stack = np.concatenate((lagged_stack, y_temp))

        return ForecastResult(predictive_draws=draws, predictive_mean=draws.mean(axis=0))
