"""Variable-selection VAR models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar.interfaces import BayesianForecaster
from bvar.models.baselines import OLSVARFitResult, OLSVARModel
from bvar.utils import lag_matrix


@dataclass(frozen=True)
class KuoMallickFitResult:
    """Posterior means from the Gibbs variable-selection VAR."""

    beta: np.ndarray
    gamma: np.ndarray
    sigma: np.ndarray
    companion: np.ndarray
    intercept_state: np.ndarray
    last_state_row: np.ndarray
    state_covariance: np.ndarray


class KuoMallickVARModel(BayesianForecaster):
    """Kuo-Mallick style Gibbs variable selection for a reduced-form VAR."""

    def __init__(
        self,
        name: str = "KM-VAR",
        lags: int = 1,
        nsave: int = 1000,
        nburn: int = 1000,
        prior_inclusion_probability: float = 0.5,
        restrict_intercepts: bool = False,
    ):
        self.name = name
        self.lags = lags
        self.nsave = nsave
        self.nburn = nburn
        self.prior_inclusion_probability = prior_inclusion_probability
        self.restrict_intercepts = restrict_intercepts

    def fit(self, y: np.ndarray) -> KuoMallickFitResult:
        """Run the Gibbs sampler and keep posterior means for forecasting."""

        _, n_series = y.shape
        y_lag = lag_matrix(y, self.lags)[self.lags :, :]
        y_target = y[self.lags :, :]
        x_eq = np.column_stack([np.ones(y_target.shape[0]), y_lag])
        p = x_eq.shape[1]
        y_vec = y_target.reshape(-1, order="F")
        x = np.kron(np.eye(n_series), x_eq)
        n = x.shape[1]
        t_obs = y_target.shape[0]

        b0 = np.zeros(n, dtype=float)
        d0 = np.eye(n, dtype=float) * 9.0
        for series_index in range(n_series):
            d0[series_index * p, series_index * p] = 100.0
        d0_inv = np.linalg.inv(d0)
        p_j = np.full(n, self.prior_inclusion_probability, dtype=float)
        gamma = np.ones(n, dtype=float)

        beta_ols = np.linalg.lstsq(x, y_vec, rcond=None)[0]
        beta_ols2 = np.linalg.lstsq(x_eq, y_target, rcond=None)[0]
        sse = (y_target - x_eq @ beta_ols2).T @ (y_target - x_eq @ beta_ols2)
        sigma = sse / max(t_obs - (p - 1), 1)
        sigma_inv = np.linalg.inv(sigma)

        beta_draws = []
        gamma_draws = []
        sigma_draws = []
        unrestricted_indices = {series_index * p for series_index in range(n_series)} if not self.restrict_intercepts else set()

        for iteration in range(self.nsave + self.nburn):
            v = np.kron(sigma_inv, np.eye(t_obs))
            x_star = x * gamma
            beta_var = np.linalg.inv(d0_inv + x_star.T @ v @ x_star)
            beta_mean = beta_var @ (d0_inv @ b0 + x_star.T @ v @ y_vec)
            beta = beta_mean + np.linalg.cholesky(beta_var).T @ np.random.randn(n)

            for j in np.random.permutation(n):
                if j in unrestricted_indices:
                    continue
                theta = beta * gamma
                theta_on = theta.copy()
                theta_off = theta.copy()
                theta_on[j] = beta[j]
                theta_off[j] = 0.0
                c_j = p_j[j] * np.exp(-0.5 * ((y_vec - x @ theta_on).T @ v @ (y_vec - x @ theta_on)))
                d_j = (1.0 - p_j[j]) * np.exp(-0.5 * ((y_vec - x @ theta_off).T @ v @ (y_vec - x @ theta_off)))
                p_tilde = c_j / (c_j + d_j)
                gamma[j] = 1.0 if np.random.rand() < p_tilde else 0.0

            theta = (beta * gamma).reshape(p, n_series, order="F")
            residuals = y_target - x_eq @ theta
            sigma = residuals.T @ residuals / t_obs
            sigma_inv = np.linalg.inv(sigma)

            if iteration >= self.nburn:
                beta_draws.append(beta.copy())
                gamma_draws.append(gamma.copy())
                sigma_draws.append(sigma.copy())

        beta_mean = np.mean(np.stack(beta_draws, axis=0), axis=0).reshape(p, n_series, order="F")
        gamma_mean = np.mean(np.stack(gamma_draws, axis=0), axis=0).reshape(p, n_series, order="F")
        sigma_mean = np.mean(np.stack(sigma_draws, axis=0), axis=0)

        top_block = beta_mean[1:, :].T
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
        intercept_state[:n_series] = beta_mean[0, :]
        state_covariance = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
        state_covariance[:n_series, :n_series] = sigma_mean
        if self.lags == 1:
            last_state_row = y[-1, :]
        else:
            last_state_row = np.concatenate([y[-1, :], x_eq[-1, 1 : n_series * (self.lags - 1) + 1]])

        return KuoMallickFitResult(
            beta=beta_mean,
            gamma=gamma_mean,
            sigma=sigma_mean,
            companion=companion,
            intercept_state=intercept_state,
            last_state_row=last_state_row,
            state_covariance=state_covariance,
        )

    def forecast(self, fitted_model: KuoMallickFitResult, horizon: int, ndraws: int) -> np.ndarray:
        """Forecast using posterior mean coefficients from the Gibbs sampler."""

        base_model = OLSVARModel(name=self.name, lags=self.lags)
        return base_model.forecast(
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
