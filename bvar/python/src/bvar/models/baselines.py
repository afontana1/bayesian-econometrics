"""Baseline VAR and AR models ported from the MATLAB forecasting code."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar.interfaces import BayesianForecaster
from bvar.utils import lag_matrix


@dataclass(frozen=True)
class OLSVARFitResult:
    """Posterior-like objects for the plug-in OLS VAR forecast."""

    beta: np.ndarray
    sigma: np.ndarray
    companion: np.ndarray
    intercept_state: np.ndarray
    last_state_row: np.ndarray
    state_covariance: np.ndarray


class OLSVARModel(BayesianForecaster):
    """Reduced-form VAR estimated by least squares."""

    def __init__(self, name: str = "OLS-VAR", lags: int = 1):
        self.name = name
        self.lags = lags

    def fit(self, y: np.ndarray) -> OLSVARFitResult:
        """Estimate an unrestricted VAR by OLS."""

        _, n_series = y.shape
        if self.lags < 1:
            raise ValueError("lags must be at least 1")
        y_lag = lag_matrix(y, self.lags)[self.lags :, :]
        y_target = y[self.lags :, :]
        x = np.column_stack([np.ones(y_target.shape[0]), y_lag])
        beta = np.linalg.lstsq(x, y_target, rcond=None)[0]
        residuals = y_target - x @ beta
        sigma = (residuals.T @ residuals) / y_target.shape[0]
        top_block = beta[1:, :].T
        if self.lags == 1:
            companion = top_block
        else:
            companion = np.block(
                [
                    [top_block],
                    [np.eye(n_series * (self.lags - 1)), np.zeros((n_series * (self.lags - 1), n_series))],
                ]
            )
        intercept_state = np.zeros(n_series * self.lags, dtype=float)
        intercept_state[:n_series] = beta[0, :]
        state_covariance = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
        state_covariance[:n_series, :n_series] = sigma
        if self.lags == 1:
            last_state_row = y[-1, :]
        else:
            last_state_row = np.concatenate([y[-1, :], x[-1, 1 : n_series * (self.lags - 1) + 1]])
        return OLSVARFitResult(beta=beta, sigma=sigma, companion=companion, intercept_state=intercept_state, last_state_row=last_state_row, state_covariance=state_covariance)

    def forecast(self, fitted_model: OLSVARFitResult, horizon: int, ndraws: int) -> np.ndarray:
        """Generate direct forecasts from the companion representation."""

        n_series = fitted_model.sigma.shape[0]
        forecasts = np.zeros((ndraws, horizon, n_series), dtype=float)
        transition_power = np.eye(n_series * self.lags, dtype=float)
        var_mean = np.zeros(n_series * self.lags, dtype=float)
        var_var = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
        current_state = fitted_model.last_state_row

        for step in range(horizon):
            var_mean = var_mean + transition_power @ fitted_model.intercept_state
            point = var_mean + (transition_power @ fitted_model.companion) @ current_state
            if ndraws > 1:
                var_var = var_var + transition_power @ fitted_model.state_covariance @ transition_power.T
                step_cov = var_var[:n_series, :n_series]
                if np.linalg.det(step_cov) <= 0:
                    step_cov = np.diag(np.diag(step_cov))
                forecasts[:, step, :] = np.random.multivariate_normal(point[:n_series], step_cov, size=ndraws)
            else:
                forecasts[:, step, :] = point[:n_series]
            transition_power = transition_power @ fitted_model.companion

        return forecasts


@dataclass(frozen=True)
class BayesianARFitResult:
    """Equation-by-equation autoregression posterior summaries."""

    coefficients: list[np.ndarray]
    variances: np.ndarray
    intercepts: np.ndarray
    last_histories: list[np.ndarray]


class BayesianARModel(BayesianForecaster):
    """Independent Bayesian autoregressions for each series."""

    def __init__(self, name: str = "BAR", lags: int = 1, prior_variance: float = 10.0):
        self.name = name
        self.lags = lags
        self.prior_variance = prior_variance

    def fit(self, y: np.ndarray) -> BayesianARFitResult:
        """Estimate independent AR models with diffuse Normal-Inverse-Gamma priors."""

        y_lag = lag_matrix(y, self.lags)[self.lags :, :]
        y_target = y[self.lags :, :]
        n_series = y.shape[1]
        coefficients: list[np.ndarray] = []
        variances = np.zeros(n_series, dtype=float)
        intercepts = np.zeros(n_series, dtype=float)
        histories: list[np.ndarray] = []
        prior_precision = np.eye(self.lags + 1) / self.prior_variance

        for series_index in range(n_series):
            lag_cols = [series_index + lag * n_series for lag in range(self.lags)]
            x = np.column_stack([np.ones(y_target.shape[0]), y_lag[:, lag_cols]])
            yy = y_target[:, series_index]
            ols = np.linalg.lstsq(x, yy, rcond=None)[0]
            v_post = np.linalg.inv(prior_precision + x.T @ x)
            a_post = v_post @ (x.T @ x @ ols)
            residuals = yy - x @ ols
            sse = residuals @ residuals
            s_post = sse + (a_post - ols) @ ((x.T @ x) @ prior_precision) @ (a_post - ols)
            coefficients.append(a_post[1:])
            intercepts[series_index] = a_post[0]
            variances[series_index] = s_post / y_target.shape[0]
            histories.append(y[-self.lags :, series_index].copy())

        return BayesianARFitResult(coefficients=coefficients, variances=variances, intercepts=intercepts, last_histories=histories)

    def forecast(self, fitted_model: BayesianARFitResult, horizon: int, ndraws: int) -> np.ndarray:
        """Simulate or return point forecasts from the independent AR systems."""

        n_series = len(fitted_model.coefficients)
        draws = np.zeros((ndraws, horizon, n_series), dtype=float)
        for series_index in range(n_series):
            coeffs = fitted_model.coefficients[series_index]
            history = fitted_model.last_histories[series_index].tolist()
            for step in range(horizon):
                x = np.array([1.0, *history[::-1]], dtype=float)
                mean = fitted_model.intercepts[series_index] + coeffs @ x[1:]
                if ndraws > 1:
                    draws[:, step, series_index] = mean + np.sqrt(fitted_model.variances[series_index]) * np.random.randn(ndraws)
                else:
                    draws[:, step, series_index] = mean
                history.append(float(mean))
                history = history[-self.lags :]
        return draws
