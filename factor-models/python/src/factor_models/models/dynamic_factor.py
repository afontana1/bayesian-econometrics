"""Dynamic factor model with VAR state dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factor_models.interfaces import Estimator
from factor_models.models.base import FactorModelResult, GibbsConfiguration
from factor_models.preprocessing.transforms import principal_components
from factor_models.sampling.state_space import forward_filter_backward_sample
from factor_models.types import Array
from factor_models.utils.stats import draw_inverse_wishart
from factor_models.utils.var import estimate_var


@dataclass(slots=True)
class DynamicFactorModelConfig(GibbsConfiguration):
    """Configuration for the dynamic factor model."""

    n_factors: int = 3
    n_lags: int = 1
    var_scale_prior_df: int | None = None
    observation_scale_prior: float = 3.0
    observation_alpha_prior: float = 0.001


@dataclass(slots=True)
class DynamicFactorModelResult(FactorModelResult):
    """Posterior outputs specific to the dynamic factor model."""

    transition_mean: Array
    state_covariance_mean: Array
    transition_draws: Array
    state_covariance_draws: Array


class DynamicFactorModel(Estimator[Array, DynamicFactorModelResult]):
    """Bayesian dynamic factor model with a VAR transition equation."""

    def __init__(self, config: DynamicFactorModelConfig) -> None:
        self.config = config

    def fit(self, data: Array) -> DynamicFactorModelResult:
        """Estimate the dynamic factor model."""

        x = np.asarray(data, dtype=float)
        x = x - x.mean(axis=0, keepdims=True)
        n_obs, n_series = x.shape
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        standardized = x / x.std(axis=0, ddof=0, keepdims=True)
        pc = principal_components(standardized, cfg.n_factors)
        q_matrix, r_matrix = np.linalg.qr(pc.loadings.T)
        loadings_seed = r_matrix
        factor_seed = pc.factors @ q_matrix
        identification_matrix = loadings_seed[:, : cfg.n_factors]
        loadings = np.hstack(
            [
                np.eye(cfg.n_factors),
                np.linalg.inv(identification_matrix) @ loadings_seed[:, cfg.n_factors : n_series],
            ]
        ).T
        factors = factor_seed @ identification_matrix

        residuals = standardized - factors @ loadings.T
        noise_covariance = np.diag(np.diag(residuals.T @ residuals / n_obs))
        var_fit = estimate_var(factors, cfg.n_lags)
        transition = np.vstack(
            [
                var_fit.coefficients_by_equation.reshape(cfg.n_factors, cfg.n_factors * cfg.n_lags),
                np.eye(cfg.n_factors * max(cfg.n_lags - 1, 0), cfg.n_factors * cfg.n_lags),
            ]
        )
        state_covariance = np.zeros((cfg.n_factors * cfg.n_lags, cfg.n_factors * cfg.n_lags), dtype=float)
        state_covariance[: cfg.n_factors, : cfg.n_factors] = var_fit.covariance
        initial_state_mean = np.zeros(cfg.n_factors * cfg.n_lags)
        initial_state_covariance = np.eye(cfg.n_factors * cfg.n_lags)
        sampled_index = np.arange(cfg.n_factors * cfg.n_lags)
        saved = cfg.n_saved_draws

        loading_draws = np.zeros((saved, n_series, cfg.n_factors), dtype=float)
        factor_draws = np.zeros((saved, n_obs, cfg.n_factors), dtype=float)
        noise_draws = np.zeros((saved, n_series), dtype=float)
        transition_draws = np.zeros((saved, cfg.n_factors, cfg.n_factors * cfg.n_lags), dtype=float)
        state_cov_draws = np.zeros((saved, cfg.n_factors, cfg.n_factors), dtype=float)

        prior_df = cfg.var_scale_prior_df or (cfg.n_factors + 2)
        save_index = 0
        for draw in range(cfg.n_draws):
            state_draws = forward_filter_backward_sample(
                standardized,
                initial_state_mean,
                initial_state_covariance,
                loadings,
                noise_covariance,
                transition,
                state_covariance,
                sampled_index,
                rng,
            )
            factors = state_draws[:, : cfg.n_factors]
            factors = factors - factors.mean(axis=0, keepdims=True)

            state_scales = np.zeros(cfg.n_factors)
            for factor_idx in range(cfg.n_factors):
                fit = estimate_var(factors[:, [factor_idx]], cfg.n_lags)
                state_scales[factor_idx] = fit.covariance.item()

            q_prior = np.diag(state_scales)
            unrestricted_var = estimate_var(factors, cfg.n_lags)
            b_hat = unrestricted_var.coefficients_by_equation.reshape(cfg.n_factors, cfg.n_factors * cfg.n_lags)
            z = np.column_stack([factors[cfg.n_lags - lag - 1 : n_obs - lag - 1] for lag in range(cfg.n_lags)])
            prior_variance = np.diag(np.kron(1.0 / state_scales, 1.0 / np.arange(1, cfg.n_lags + 1)))
            posterior_variance = np.linalg.inv(np.linalg.inv(prior_variance) + z.T @ z)
            posterior_mean = posterior_variance @ z.T @ z @ b_hat.T
            q_post = (
                b_hat @ z.T @ z @ b_hat.T
                + q_prior
                + (n_obs - cfg.n_lags) * unrestricted_var.covariance
                - posterior_mean.T @ (np.linalg.inv(prior_variance) + z.T @ z) @ posterior_mean
            )
            q_draw = draw_inverse_wishart(q_post, n_obs + prior_df, rng)
            beta_vec = posterior_mean.ravel(order="F") + np.linalg.cholesky(
                np.kron(q_draw, posterior_variance)
            ).T @ rng.standard_normal(cfg.n_factors * cfg.n_factors * cfg.n_lags)
            beta_draw = beta_vec.reshape(cfg.n_factors, cfg.n_factors * cfg.n_lags, order="F")
            transition[: cfg.n_factors, :] = beta_draw
            while np.max(np.abs(np.linalg.eigvals(transition))) > 0.999:
                beta_vec = posterior_mean.ravel(order="F") + np.linalg.cholesky(
                    np.kron(q_draw, posterior_variance)
                ).T @ rng.standard_normal(cfg.n_factors * cfg.n_factors * cfg.n_lags)
                beta_draw = beta_vec.reshape(cfg.n_factors, cfg.n_factors * cfg.n_lags, order="F")
                transition[: cfg.n_factors, :] = beta_draw

            state_covariance[: cfg.n_factors, : cfg.n_factors] = q_draw

            ols_loadings = np.linalg.solve(factors.T @ factors, factors.T @ x[:, cfg.n_factors :])
            loadings = np.hstack([np.eye(cfg.n_factors), ols_loadings]).T
            for series_idx in range(n_series):
                residual = x[:, series_idx] - factors @ loadings[series_idx]
                r_bar = (
                    cfg.observation_scale_prior
                    + residual.T @ residual
                    + loadings[series_idx]
                    @ np.linalg.inv(np.eye(cfg.n_factors) + np.linalg.inv(factors.T @ factors))
                    @ loadings[series_idx]
                )
                chi_square = rng.chisquare(n_obs + cfg.observation_alpha_prior)
                noise_covariance[series_idx, series_idx] = r_bar / chi_square

            if draw >= cfg.n_burn_in and (draw - cfg.n_burn_in) % cfg.thinning == 0:
                loading_draws[save_index] = loadings[:n_series]
                factor_draws[save_index] = factors
                noise_draws[save_index] = np.diag(noise_covariance)
                transition_draws[save_index] = transition[: cfg.n_factors]
                state_cov_draws[save_index] = q_draw
                save_index += 1

        return DynamicFactorModelResult(
            factors_mean=factor_draws.mean(axis=0),
            loadings_mean=loading_draws.mean(axis=0),
            noise_variance_mean=noise_draws.mean(axis=0),
            factor_draws=factor_draws,
            loading_draws=loading_draws,
            noise_variance_draws=noise_draws,
            transition_mean=transition_draws.mean(axis=0),
            state_covariance_mean=state_cov_draws.mean(axis=0),
            transition_draws=transition_draws,
            state_covariance_draws=state_cov_draws,
        )
