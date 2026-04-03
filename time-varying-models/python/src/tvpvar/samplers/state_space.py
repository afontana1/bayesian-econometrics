"""Reusable state-space sampling routines."""

from __future__ import annotations

import numpy as np

from ..utils.random import multivariate_normal


class ForwardFilterBackwardSampler:
    """Random-walk state-space sampler used across coefficient and volatility updates."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def sample(
        self,
        observations: np.ndarray,
        design_matrices: np.ndarray,
        observation_covariances: np.ndarray,
        state_covariance: np.ndarray,
        prior_mean: np.ndarray,
        prior_covariance: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Sample a full latent-state path with a Carter-Kohn style FFBS algorithm."""

        observations = np.asarray(observations, dtype=float)
        design_matrices = np.asarray(design_matrices, dtype=float)
        observation_covariances = np.asarray(observation_covariances, dtype=float)
        prior_mean = np.asarray(prior_mean, dtype=float).reshape(-1)
        prior_covariance = np.asarray(prior_covariance, dtype=float)

        n_time = observations.shape[0]
        state_dim = prior_mean.size
        filtered_means = np.zeros((n_time, state_dim), dtype=float)
        filtered_covariances = np.zeros((n_time, state_dim, state_dim), dtype=float)
        log_likelihood = 0.0

        predicted_mean = prior_mean.copy()
        predicted_covariance = prior_covariance.copy()
        identity = np.eye(state_dim)

        for t in range(n_time):
            h_t = design_matrices[t]
            r_t = observation_covariances[t]
            innovation = observations[t] - h_t @ predicted_mean
            forecast_covariance = h_t @ predicted_covariance @ h_t.T + r_t
            gain = predicted_covariance @ h_t.T @ np.linalg.inv(forecast_covariance)
            updated_mean = predicted_mean + gain @ innovation
            updated_covariance = (identity - gain @ h_t) @ predicted_covariance

            sign, logdet = np.linalg.slogdet(forecast_covariance)
            if sign > 0:
                quad = innovation.T @ np.linalg.solve(forecast_covariance, innovation)
                log_likelihood -= 0.5 * (logdet + quad)

            filtered_means[t] = updated_mean
            filtered_covariances[t] = 0.5 * (updated_covariance + updated_covariance.T)

            if t < n_time - 1:
                predicted_mean = updated_mean
                predicted_covariance = filtered_covariances[t] + state_covariance

        state_draws = np.zeros((n_time, state_dim), dtype=float)
        state_draws[-1] = multivariate_normal(filtered_means[-1], filtered_covariances[-1], self._rng)

        for step in range(n_time - 2, -1, -1):
            current_mean = filtered_means[step]
            current_covariance = filtered_covariances[step]
            smoothing_covariance = current_covariance + state_covariance
            smoother_gain = current_covariance @ np.linalg.inv(smoothing_covariance)
            conditional_mean = current_mean + smoother_gain @ (state_draws[step + 1] - current_mean)
            conditional_covariance = current_covariance - smoother_gain @ current_covariance
            conditional_covariance = 0.5 * (conditional_covariance + conditional_covariance.T)
            state_draws[step] = multivariate_normal(conditional_mean, conditional_covariance, self._rng)

        return state_draws, log_likelihood

