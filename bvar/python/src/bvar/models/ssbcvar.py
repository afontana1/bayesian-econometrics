"""Adaptive SSBCVAR model implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar.config import AdaptiveShrinkageConfig, MinnesotaPriorConfig
from bvar.inference import ScalableRegression
from bvar.interfaces import BayesianForecaster
from bvar.priors import MinnesotaPriorBuilder
from bvar.utils import lag_matrix, standardize_columns


@dataclass(frozen=True)
class SSBCVARFitResult:
    """Posterior objects returned after fitting SSBCVAR."""

    beta: np.ndarray
    sigma: np.ndarray
    c_matrix: np.ndarray
    pip_beta: np.ndarray
    pip_covariance: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    companion: np.ndarray
    state_covariance: np.ndarray
    intercept_state: np.ndarray
    last_state_row: np.ndarray


class SSBCVARModel(BayesianForecaster):
    """Spike-and-slab Bayesian compressed VAR with reusable Python interfaces."""

    def __init__(
        self,
        name: str,
        lags: int,
        minnesota_config: MinnesotaPriorConfig,
        adaptive_config: AdaptiveShrinkageConfig,
        standardize: bool = True,
        regression_engine: ScalableRegression | None = None,
    ):
        self.name = name
        self.lags = lags
        self.minnesota_config = minnesota_config
        self.adaptive_config = adaptive_config
        self.standardize = standardize
        self.regression_engine = regression_engine or ScalableRegression()
        self.prior_builder = MinnesotaPriorBuilder(minnesota_config)

    def fit(self, y: np.ndarray) -> SSBCVARFitResult:
        """Estimate posterior quantities from a multivariate time series."""

        _, n_series = y.shape
        n_coefficients = n_series * self.lags + 1

        if self.standardize:
            y_working, means, scales = standardize_columns(y)
        else:
            y_working = y.copy()
            means = np.zeros(n_series, dtype=float)
            scales = np.ones(n_series, dtype=float)

        y_lag = lag_matrix(y_working, self.lags)[self.lags :, :]
        y_target = y_working[self.lags :, :]
        t_reg = y_target.shape[0]
        x = np.column_stack([np.ones(t_reg), y_lag])
        x_new = x.copy()

        pip_beta = np.zeros((n_coefficients, n_series), dtype=float)
        pip_covariance = np.zeros((n_series, n_series), dtype=float)
        beta_post = np.zeros((n_coefficients, n_series), dtype=float)
        c_post = np.eye(n_series, dtype=float)
        sigma_diag = np.zeros(n_series, dtype=float)
        structural_residuals = np.zeros((t_reg, 0), dtype=float)

        for equation_index in range(n_series):
            prior_codes = np.concatenate(
                [np.array([1], dtype=int), np.full(n_coefficients - 1 + n_series, self.adaptive_config.coefficient_prior_code, dtype=int)]
            )

            prior_grid = [
                self.prior_builder.build_with_lambda(
                    y=y_target,
                    x=x,
                    lags=self.lags,
                    equation_index=equation_index,
                    lambda_value=lambda_value,
                )
                for lambda_value in self.adaptive_config.lambda_grid
            ]
            prior_mean_grid = np.column_stack([prior.mean for prior in prior_grid])
            prior_variance_grid = np.column_stack([prior.variance for prior in prior_grid])
            main_prior = self.prior_builder.build_with_lambda(
                y=y_target,
                x=x,
                lags=self.lags,
                equation_index=equation_index,
                lambda_value=1.0,
            )

            beta_means, _, lambdas, _ = self.regression_engine.fit(
                y=y_target[:, equation_index],
                x=x_new,
                a=0.01,
                b=0.01,
                prior_mean=main_prior.mean[: x_new.shape[1]],
                prior_variance=main_prior.variance[: x_new.shape[1]],
                prior_mean_grid=prior_mean_grid[: x_new.shape[1], :],
                prior_variance_grid=prior_variance_grid[: x_new.shape[1], :],
                lambda_value=self.adaptive_config.lambda_override or self.minnesota_config.lambda_value,
                prior_codes=prior_codes[: x_new.shape[1]],
                hyperprior_mode=self.adaptive_config.hyperprior_mode,
                a_prior=self.adaptive_config.a_prior,
                b_prior=self.adaptive_config.b_prior,
            )

            rhs = np.column_stack([np.ones(t_reg), y_lag, structural_residuals]) if structural_residuals.size else np.column_stack([np.ones(t_reg), y_lag])
            equation_residuals = y_target[:, equation_index] - rhs @ beta_means
            sigma_diag[equation_index] = float((equation_residuals @ equation_residuals) / t_reg)

            if structural_residuals.size:
                c_post[equation_index, :equation_index] = beta_means[n_coefficients:]
                pip_covariance[equation_index, :equation_index] = lambdas[n_coefficients:]

            beta_post[:, equation_index] = beta_means[:n_coefficients]
            pip_beta[:, equation_index] = lambdas[:n_coefficients]

            if equation_index < n_series - 1:
                appended = equation_residuals[:, None]
                if self.standardize:
                    denom = appended.std(axis=0, ddof=0)
                    appended = (appended - appended.mean(axis=0)) / np.where(denom == 0.0, 1.0, denom)
                structural_residuals = np.column_stack([structural_residuals, appended]) if structural_residuals.size else appended
                x_new = np.column_stack([x_new, appended])

        sigma_post = c_post @ np.diag(sigma_diag) @ c_post.T
        companion = np.block(
            [
                [beta_post[1:, :].T],
                [np.eye(n_series * (self.lags - 1)), np.zeros((n_series * (self.lags - 1), n_series))],
            ]
        )
        state_covariance = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
        state_covariance[:n_series, :n_series] = sigma_post
        intercept_state = np.zeros(n_series * self.lags, dtype=float)
        intercept_state[:n_series] = beta_post[0, :]
        last_state_row = np.concatenate([y_working[-1, :], x[-1, 1 : n_series * (self.lags - 1) + 1]])

        return SSBCVARFitResult(
            beta=beta_post,
            sigma=sigma_post,
            c_matrix=c_post,
            pip_beta=pip_beta,
            pip_covariance=pip_covariance,
            means=means,
            scales=scales,
            companion=companion,
            state_covariance=state_covariance,
            intercept_state=intercept_state,
            last_state_row=last_state_row,
        )

    def forecast(self, fitted_model: SSBCVARFitResult, horizon: int, ndraws: int) -> np.ndarray:
        """Generate forecast paths using the companion-form state representation."""

        n_series = fitted_model.sigma.shape[0]
        y_pred = np.zeros((ndraws, horizon, n_series), dtype=float)
        var_mean = np.zeros(n_series * self.lags, dtype=float)
        var_var = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
        transition_power = np.eye(n_series * self.lags, dtype=float)
        current_state = fitted_model.last_state_row

        for step in range(horizon):
            var_mean = var_mean + transition_power @ fitted_model.intercept_state
            forecasts = var_mean + (transition_power @ fitted_model.companion) @ current_state
            if ndraws > 1:
                var_var = var_var + transition_power @ fitted_model.state_covariance @ transition_power.T
                step_covariance = var_var[:n_series, :n_series]
                if np.linalg.det(step_covariance) <= 0:
                    step_covariance = np.diag(np.diag(step_covariance))
                draws = np.random.multivariate_normal(mean=forecasts[:n_series], cov=step_covariance, size=ndraws)
            else:
                draws = np.repeat(forecasts[:n_series][None, :], ndraws, axis=0)
            y_pred[:, step, :] = fitted_model.means + fitted_model.scales * draws
            transition_power = transition_power @ fitted_model.companion

        return y_pred
