"""Factor-augmented VAR model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factor_models.interfaces import Estimator
from factor_models.models.base import GibbsConfiguration
from factor_models.preprocessing.transforms import (
    PreparedFAVARData,
    prepare_favar_inputs,
    principal_components,
    rotate_factors_for_favar,
)
from factor_models.sampling.state_space import forward_filter_backward_sample
from factor_models.types import Array, FAVARDataSet
from factor_models.utils.linalg import lag_matrix, ols_via_svd
from factor_models.utils.stats import draw_inverse_wishart


@dataclass(slots=True)
class FAVARConfig(GibbsConfiguration):
    """Configuration for the FAVAR model."""

    n_factors: int = 2
    n_lags: int = 2
    store_impulse_responses: bool = True
    impulse_horizon: int = 21
    use_pca_factors: bool = True
    loading_prior_variance: float = 4.0
    sigma_alpha_prior: float = 0.01
    sigma_beta_prior: float = 0.01


@dataclass(slots=True)
class FAVARResult:
    """Posterior summaries and optional impulse responses from a FAVAR fit."""

    factors_mean: Array
    loadings_mean: Array
    sigma_mean: Array
    phi_mean: Array
    state_covariance_mean: Array
    impulse_response_quantiles: Array | None
    factor_draws: Array
    loading_draws: Array
    sigma_draws: Array
    phi_draws: Array
    state_covariance_draws: Array
    variable_names: list[str]


class FAVARModel(Estimator[FAVARDataSet | PreparedFAVARData, FAVARResult]):
    """Bayesian structural FAVAR with analyst-friendly data interfaces."""

    def __init__(self, config: FAVARConfig) -> None:
        self.config = config

    def fit(self, data: FAVARDataSet | PreparedFAVARData) -> FAVARResult:
        """Estimate the FAVAR model from raw or preprocessed data."""

        prepared = prepare_favar_inputs(data) if isinstance(data, FAVARDataSet) else data
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        x = prepared.x
        y = prepared.y
        n_obs, n_series = x.shape
        n_observed = y.shape[1]
        state_dim = cfg.n_factors + n_observed

        x_standardized = x / x.std(axis=0, ddof=0, keepdims=True)
        y_standardized = y / y.std(axis=0, ddof=0, keepdims=True)
        pc = principal_components(x_standardized, cfg.n_factors)
        slow_index = np.flatnonzero(prepared.slow_codes == 1)
        slow_block = x_standardized[:, slow_index]
        slow_factors = principal_components(slow_block, cfg.n_factors).factors
        rotated_factors = rotate_factors_for_favar(pc.factors, y_standardized[:, [-1]], slow_factors)

        xy = np.column_stack([x_standardized, y_standardized])
        fy = np.column_stack([rotated_factors, y_standardized])
        loadings = ols_via_svd(xy, fy).T
        sigma = np.diag(np.diag((xy - fy @ loadings.T).T @ (xy - fy @ loadings.T) / n_obs))

        fy_lag = lag_matrix(fy, cfg.n_lags)[cfg.n_lags :, :]
        fy_target = fy[cfg.n_lags :, :]
        phi = np.linalg.solve(fy_lag.T @ fy_lag, fy_lag.T @ fy_target).T
        sse = (fy_target - fy_lag @ phi.T).T @ (fy_target - fy_lag @ phi.T)
        state_covariance = sse / (n_obs - state_dim)

        companion_cov = np.zeros((state_dim * cfg.n_lags, state_dim * cfg.n_lags), dtype=float)
        companion_cov[:state_dim, :state_dim] = state_covariance
        companion_transition = np.vstack(
            [
                phi,
                np.eye(state_dim * max(cfg.n_lags - 1, 0), state_dim * cfg.n_lags),
            ]
        )

        saved = cfg.n_saved_draws
        factor_draws = np.zeros((saved, n_obs, state_dim), dtype=float)
        loading_draws = np.zeros((saved, n_series + n_observed, state_dim), dtype=float)
        sigma_draws = np.zeros((saved, n_series + n_observed), dtype=float)
        phi_draws = np.zeros((saved, state_dim, state_dim * cfg.n_lags), dtype=float)
        state_cov_draws = np.zeros((saved, state_dim, state_dim), dtype=float)
        impulse_draws = (
            np.zeros((saved, n_series + n_observed, cfg.impulse_horizon), dtype=float)
            if cfg.store_impulse_responses
            else None
        )

        initial_state_mean = np.zeros(state_dim * cfg.n_lags)
        initial_state_covariance = np.eye(state_dim * cfg.n_lags)
        sampled_index = np.arange(cfg.n_factors * cfg.n_lags)
        save_index = 0
        for draw in range(cfg.n_draws):
            if not cfg.use_pca_factors:
                fy = forward_filter_backward_sample(
                    xy,
                    initial_state_mean,
                    initial_state_covariance,
                    loadings,
                    sigma,
                    companion_transition,
                    companion_cov,
                    sampled_index,
                    rng,
                )
                fy = fy - fy.mean(axis=0, keepdims=True)

            for series_idx in range(n_series):
                if series_idx >= cfg.n_factors:
                    posterior_variance = np.linalg.inv(
                        np.eye(state_dim) / cfg.loading_prior_variance + (fy.T @ fy) / sigma[series_idx, series_idx]
                    )
                    posterior_mean = posterior_variance @ (fy.T @ x_standardized[:, series_idx] / sigma[series_idx, series_idx])
                    loadings[series_idx] = rng.multivariate_normal(posterior_mean, posterior_variance)

                residual = x_standardized[:, series_idx] - fy @ loadings[series_idx]
                s1 = cfg.sigma_alpha_prior / 2.0 + n_obs / 2.0
                s2 = cfg.sigma_beta_prior / 2.0 + residual.T @ residual / 2.0
                sigma[series_idx, series_idx] = 1.0 / rng.gamma(s1, 1.0 / s2)

            fy_lag = lag_matrix(fy, cfg.n_lags)[cfg.n_lags :, :]
            fy_target = fy[cfg.n_lags :, :]
            phi_ols = np.linalg.solve(fy_lag.T @ fy_lag, fy_lag.T @ fy_target).T
            phi_ols_vec = phi_ols.ravel(order="F")
            posterior_covariance = np.kron(state_covariance, np.linalg.inv(fy_lag.T @ fy_lag))
            phi_vec = phi_ols_vec + np.linalg.cholesky(posterior_covariance).T @ rng.standard_normal(phi_ols_vec.size)
            phi = phi_vec.reshape(state_dim, state_dim * cfg.n_lags, order="F")

            companion_transition[:state_dim, :] = phi
            sse = (fy_target - fy_lag @ phi_ols.T).T @ (fy_target - fy_lag @ phi_ols.T)
            state_covariance = draw_inverse_wishart(sse, n_obs - state_dim, rng)
            companion_cov[:state_dim, :state_dim] = state_covariance

            if draw >= cfg.n_burn_in and (draw - cfg.n_burn_in) % cfg.thinning == 0:
                factor_draws[save_index] = fy
                loading_draws[save_index] = loadings
                sigma_draws[save_index] = np.diag(sigma)
                phi_draws[save_index] = phi
                state_cov_draws[save_index] = state_covariance

                if impulse_draws is not None:
                    shock = np.linalg.cholesky(state_covariance).T
                    normalizer = np.diag(np.diag(shock))
                    shock = np.linalg.solve(normalizer, shock)
                    big_j = np.zeros((state_dim, state_dim * cfg.n_lags))
                    big_j[:state_dim, :state_dim] = np.eye(state_dim)
                    responses = np.zeros((state_dim, state_dim * cfg.impulse_horizon))
                    responses[:, :state_dim] = shock
                    transition_power = companion_transition.copy()
                    for horizon_idx in range(1, cfg.impulse_horizon):
                        start = horizon_idx * state_dim
                        stop = (horizon_idx + 1) * state_dim
                        responses[:, start:stop] = big_j @ transition_power @ big_j.T @ shock
                        transition_power = transition_power @ companion_transition

                    policy_responses = np.column_stack(
                        [responses[:, h * state_dim + (state_dim - 1)] for h in range(cfg.impulse_horizon)]
                    )
                    impulse_draws[save_index] = loadings @ policy_responses

                save_index += 1

        impulse_quantiles = None
        if impulse_draws is not None:
            rescaled = impulse_draws.copy()
            for idx in range(n_series):
                code = int(prepared.transformation_codes[idx])
                if code == 4:
                    rescaled[:, idx, :] = np.exp(rescaled[:, idx, :]) - 1.0
                elif code == 5:
                    rescaled[:, idx, :] = np.exp(np.cumsum(rescaled[:, idx, :], axis=1)) - 1.0
            impulse_quantiles = np.quantile(rescaled, [0.10, 0.50, 0.90], axis=0)

        return FAVARResult(
            factors_mean=factor_draws.mean(axis=0),
            loadings_mean=loading_draws.mean(axis=0),
            sigma_mean=sigma_draws.mean(axis=0),
            phi_mean=phi_draws.mean(axis=0),
            state_covariance_mean=state_cov_draws.mean(axis=0),
            impulse_response_quantiles=impulse_quantiles,
            factor_draws=factor_draws,
            loading_draws=loading_draws,
            sigma_draws=sigma_draws,
            phi_draws=phi_draws,
            state_covariance_draws=state_cov_draws,
            variable_names=prepared.names_xy,
        )
