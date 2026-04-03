"""State-space simulation smoother used by dynamic models."""

from __future__ import annotations

import numpy as np

from factor_models.types import Array
from factor_models.utils.stats import draw_multivariate_normal


def forward_filter_backward_sample(
    data: Array,
    initial_state_mean: Array,
    initial_state_covariance: Array,
    observation_matrix: Array,
    observation_covariance: Array,
    transition_matrix: Array,
    state_covariance: Array,
    sampled_index: Array,
    rng: np.random.Generator,
) -> Array:
    """Sample latent states with a Carter-Kohn style simulation smoother."""

    n_obs, _ = data.shape
    full_state_dim = initial_state_mean.shape[0]
    observed_state_dim = observation_matrix.shape[1]
    predicted_mean = initial_state_mean.copy()
    predicted_covariance = initial_state_covariance.copy()
    filtered_means = np.zeros((n_obs, full_state_dim), dtype=float)
    filtered_covariances = np.zeros((n_obs, full_state_dim, full_state_dim), dtype=float)

    for t in range(n_obs):
        y_t = data[t]
        innovation = y_t - observation_matrix @ predicted_mean[:observed_state_dim]
        innovation_covariance = (
            observation_matrix @ predicted_covariance[:observed_state_dim, :observed_state_dim] @ observation_matrix.T
            + observation_covariance
        )
        innovation_covariance_inv = np.linalg.inv(innovation_covariance)

        filtered_mean = predicted_mean + (
            predicted_covariance[:, :observed_state_dim] @ observation_matrix.T @ innovation_covariance_inv @ innovation
        )
        filtered_covariance = predicted_covariance - (
            predicted_covariance[:, :observed_state_dim]
            @ observation_matrix.T
            @ innovation_covariance_inv
            @ observation_matrix
            @ predicted_covariance[:observed_state_dim, :]
        )

        filtered_means[t] = filtered_mean
        filtered_covariances[t] = filtered_covariance

        if t < n_obs - 1:
            predicted_mean = transition_matrix @ filtered_mean
            predicted_covariance = transition_matrix @ filtered_covariance @ transition_matrix.T + state_covariance

    state_draws = np.zeros_like(filtered_means)
    terminal_mean = filtered_means[-1].copy()
    terminal_covariance = filtered_covariances[-1]
    state_draws[-1] = terminal_mean
    state_draws[-1, sampled_index] = draw_multivariate_normal(
        terminal_mean[sampled_index],
        terminal_covariance[np.ix_(sampled_index, sampled_index)],
        rng,
    )

    reduced_state_cov = state_covariance[:observed_state_dim, :observed_state_dim]
    reduced_transition = transition_matrix[:observed_state_dim, :]
    for t in range(n_obs - 2, -1, -1):
        next_reduced = state_draws[t + 1, :observed_state_dim]
        filtered_mean = filtered_means[t]
        filtered_covariance = filtered_covariances[t]
        forecast_covariance = reduced_transition @ filtered_covariance @ reduced_transition.T + reduced_state_cov
        forecast_covariance_inv = np.linalg.inv(forecast_covariance)
        innovation = next_reduced - reduced_transition @ filtered_mean

        smoothed_mean = filtered_mean + (
            filtered_covariance @ reduced_transition.T @ forecast_covariance_inv @ innovation
        )
        smoothed_covariance = filtered_covariance - (
            filtered_covariance @ reduced_transition.T @ forecast_covariance_inv @ reduced_transition @ filtered_covariance
        )

        state_draws[t] = smoothed_mean
        state_draws[t, sampled_index] = draw_multivariate_normal(
            smoothed_mean[sampled_index],
            smoothed_covariance[np.ix_(sampled_index, sampled_index)],
            rng,
        )

    return state_draws[:, :observed_state_dim]
