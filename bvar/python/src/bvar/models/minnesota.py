"""Minnesota-prior Bayesian VAR models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar.config import MinnesotaPriorConfig
from bvar.interfaces import BayesianForecaster
from bvar.models.baselines import OLSVARFitResult
from bvar.utils import lag_matrix, select_default_theta, standardize_columns


@dataclass(frozen=True)
class MinnesotaBVARFitResult(OLSVARFitResult):
    """Adds BIC diagnostics for the selected Minnesota prior."""

    lambda_value: float
    bic: float
    means: np.ndarray
    scales: np.ndarray


class MinnesotaBVARModel(BayesianForecaster):
    """Conjugate BVAR with Minnesota prior and optional lambda grid selection."""

    def __init__(
        self,
        name: str = "BVAR-Minnesota",
        lags: int = 1,
        constant: bool = True,
        standardize: bool = False,
        lambda_grid: tuple[float, ...] = tuple([*np.round(np.arange(0.5, 10.1, 0.1), 1), 50.0, 100.0]),
    ):
        self.name = name
        self.lags = lags
        self.constant = constant
        self.standardize = standardize
        self.lambda_grid = lambda_grid

    def fit(self, y: np.ndarray) -> MinnesotaBVARFitResult:
        """Estimate the Minnesota BVAR over a lambda grid and keep the best BIC model."""

        _, n_series = y.shape
        if self.lags < 1:
            raise ValueError("lags must be at least 1")
        theta = select_default_theta(n_series)
        prior_base = MinnesotaPriorConfig(delta=0.9, lambda_value=0.1, theta=theta, prior_variance=10.0)

        if self.standardize:
            y_working, means, scales = standardize_columns(y)
        else:
            y_working = y.copy()
            means = np.zeros(n_series, dtype=float)
            scales = np.ones(n_series, dtype=float)

        y_lag = lag_matrix(y_working, self.lags)[self.lags :, :]
        y_target = y_working[self.lags :, :]
        x = np.column_stack([np.ones(y_target.shape[0]), y_lag])
        if not self.constant:
            x = x[:, 1:]

        best: MinnesotaBVARFitResult | None = None
        for lambda_value in self.lambda_grid:
            prior_mean = np.zeros((x.shape[1], n_series), dtype=float)
            prior_var = np.zeros((x.shape[1], x.shape[1]), dtype=float)
            for lag in range(1, self.lags + 1):
                for variable_index in range(n_series):
                    row = (1 if self.constant else 0) + (lag - 1) * n_series + variable_index
                    if variable_index < n_series and row < x.shape[1]:
                        if lag == 1:
                            prior_mean[row, variable_index] = prior_base.delta
                        scale = lambda_value
                        prior_var[row, row] = max(scale / (lag**2), 1e-8)
            prior_var += np.eye(x.shape[1]) * 1e-6
            beta = np.linalg.solve(prior_var + x.T @ x, (x.T @ y_target) + prior_var @ prior_mean)
            residuals = y_target - x @ beta
            sigma = (residuals.T @ residuals) / y_target.shape[0]
            bic = float(np.log(np.linalg.det(sigma)) + (np.log(y_target.shape[0]) / y_target.shape[0]) * beta.size)

            top_block = beta[(1 if self.constant else 0) :, :].T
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
            if self.constant:
                intercept_state[:n_series] = beta[0, :]
            if self.lags == 1:
                last_state_row = y_working[-1, :]
            else:
                start = 1 if self.constant else 0
                stop = n_series * (self.lags - 1) + start
                last_state_row = np.concatenate([y_working[-1, :], x[-1, start:stop]])
            state_covariance = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
            state_covariance[:n_series, :n_series] = sigma

            fit = MinnesotaBVARFitResult(
                beta=beta,
                sigma=sigma,
                companion=companion,
                intercept_state=intercept_state,
                last_state_row=last_state_row,
                state_covariance=state_covariance,
                lambda_value=float(lambda_value),
                bic=bic,
                means=means,
                scales=scales,
            )
            if best is None or fit.bic < best.bic:
                best = fit

        assert best is not None
        return best

    def forecast(self, fitted_model: MinnesotaBVARFitResult, horizon: int, ndraws: int) -> np.ndarray:
        """Forecast from the selected Minnesota BVAR fit."""

        from bvar.models.baselines import OLSVARModel

        base_model = OLSVARModel(name=self.name, lags=self.lags)
        draws = base_model.forecast(
            OLSVARFitResult(
                beta=fitted_model.beta,
                sigma=fitted_model.sigma,
                companion=fitted_model.companion,
                intercept_state=fitted_model.intercept_state,
                last_state_row=fitted_model.last_state_row,
                state_covariance=fitted_model.state_covariance,
            ),
            horizon=horizon,
            ndraws=ndraws,
        )
        return fitted_model.means + fitted_model.scales * draws
