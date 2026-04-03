"""Static Bayesian factor model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from factor_models.interfaces import Estimator
from factor_models.models.base import FactorModelResult, GibbsConfiguration
from factor_models.preprocessing.transforms import principal_components
from factor_models.types import Array
from factor_models.utils.stats import draw_left_truncated_normal


@dataclass(slots=True)
class StaticFactorModelConfig(GibbsConfiguration):
    """Configuration for the static Bayesian factor model."""

    n_factors: int = 3
    loading_prior_variance: float = 1.0
    sigma_shape_prior: float = 5.0
    sigma_scale_prior: float = 0.1


class StaticBayesianFactorModel(Estimator[Array, FactorModelResult]):
    """Bayesian factor model with diagonal idiosyncratic covariance."""

    def __init__(self, config: StaticFactorModelConfig) -> None:
        self.config = config

    def fit(self, data: Array) -> FactorModelResult:
        """Estimate the static Bayesian factor model."""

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
        factors = rng.standard_normal((n_obs, cfg.n_factors))
        saved = cfg.n_saved_draws
        loading_draws = np.zeros((saved, n_series, cfg.n_factors), dtype=float)
        factor_draws = np.zeros((saved, n_obs, cfg.n_factors), dtype=float)
        noise_draws = np.zeros((saved, n_series), dtype=float)

        save_index = 0
        for draw in range(cfg.n_draws):
            for t in range(n_obs):
                factor_variance = np.linalg.inv(np.eye(cfg.n_factors) + loadings.T @ np.linalg.inv(noise_covariance) @ loadings)
                factor_mean = factor_variance @ loadings.T @ np.linalg.inv(noise_covariance) @ x[t]
                factors[t] = rng.multivariate_normal(factor_mean, factor_variance)

            for series_idx in range(n_series):
                residual = x[:, series_idx] - factors @ loadings[series_idx]
                shape = cfg.sigma_shape_prior + n_obs / 2.0
                scale = cfg.sigma_scale_prior + residual.T @ residual / 2.0
                noise_covariance[series_idx, series_idx] = 1.0 / rng.gamma(shape, 1.0 / scale)

                if series_idx < cfg.n_factors:
                    posterior_variance = np.linalg.inv(
                        np.linalg.inv(np.eye(series_idx + 1))
                        + (factors[:, : series_idx + 1].T @ factors[:, : series_idx + 1]) / noise_covariance[series_idx, series_idx]
                    )
                    posterior_mean = posterior_variance @ (
                        factors[:, : series_idx + 1].T @ x[:, series_idx] / noise_covariance[series_idx, series_idx]
                    )
                    identified_row = np.zeros(cfg.n_factors)
                    if series_idx > 0:
                        chol_block = np.linalg.cholesky(posterior_variance[:series_idx, :series_idx])
                        identified_row[:series_idx] = posterior_mean[:series_idx] + chol_block.T @ rng.standard_normal(series_idx)
                    identified_row[series_idx] = draw_left_truncated_normal(
                        posterior_mean[series_idx],
                        posterior_variance[series_idx, series_idx],
                        0.0,
                        rng,
                    )
                    loadings[series_idx] = identified_row
                else:
                    prior_precision = np.eye(cfg.n_factors) / cfg.loading_prior_variance
                    posterior_variance = np.linalg.inv(
                        prior_precision + (factors.T @ factors) / noise_covariance[series_idx, series_idx]
                    )
                    posterior_mean = posterior_variance @ (
                        factors.T @ x[:, series_idx] / noise_covariance[series_idx, series_idx]
                    )
                    loadings[series_idx] = rng.multivariate_normal(posterior_mean, posterior_variance)

            if draw >= cfg.n_burn_in and (draw - cfg.n_burn_in) % cfg.thinning == 0:
                loading_draws[save_index] = loadings
                factor_draws[save_index] = factors
                noise_draws[save_index] = np.diag(noise_covariance)
                save_index += 1

        return FactorModelResult(
            factors_mean=factor_draws.mean(axis=0),
            loadings_mean=loading_draws.mean(axis=0),
            noise_variance_mean=noise_draws.mean(axis=0),
            factor_draws=factor_draws,
            loading_draws=loading_draws,
            noise_variance_draws=noise_draws,
        )
