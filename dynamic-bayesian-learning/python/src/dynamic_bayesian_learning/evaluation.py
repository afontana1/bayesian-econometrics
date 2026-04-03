"""Model-selection logic based on discounted predictive likelihoods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EvaluationResults:
    """Summary of the dynamic model-selection stage."""
    selected_model_index: np.ndarray
    selected_alpha: np.ndarray
    best_model_forecasts: np.ndarray
    best_log_predictive_likelihood: np.ndarray
    selected_hyperparameters: np.ndarray
    average_predictive_log_likelihood: float
    number_included_regressors: np.ndarray
    regressor_inclusion_counts: np.ndarray
    total_inclusion_counts: np.ndarray


def evaluate_models(
    model_index: np.ndarray,
    y_pred: np.ndarray,
    log_predictive_likelihood: np.ndarray,
    alpha_grid: np.ndarray,
    burn_in: int,
    country_count: int,
) -> EvaluationResults:
    """Reproduce the post-estimation model comparison from the MATLAB script."""
    time_steps = log_predictive_likelihood.shape[0]
    restricted_index = np.where(
        (model_index[:, 0] <= 10.0)
        & (model_index[:, 1] <= 0.5)
        & (model_index[:, 2] <= 10.0)
        & (model_index[:, 3] <= 10.0)
        & (model_index[:, 4] <= 0.0)
        & (model_index[:, 5] <= 10.0)
        & (model_index[:, 6] <= 10.0)
        & (model_index[:, 7] <= 10.0)
        & (model_index[:, 8] <= 10.0)
        & (model_index[:, 9] <= 10.0)
        & (model_index[:, 10] <= 10.0)
        & (model_index[:, 11] <= 10.0)
        & (model_index[:, 12] <= 1.0)
        & (model_index[:, 13] <= 1.0)
    )[0]

    discounted_log_predictive_likelihood = np.full((time_steps, model_index.shape[0], alpha_grid.size), np.nan, dtype=float)
    selected_model_index = np.full(time_steps, np.nan, dtype=float)
    alpha_candidates = np.full((time_steps, alpha_grid.size), np.nan, dtype=float)
    log_scores = np.full((time_steps, alpha_grid.size), np.nan, dtype=float)
    selected_alpha = np.full(time_steps, np.nan, dtype=float)
    best_model_forecasts = np.full((time_steps, country_count), np.nan, dtype=float)
    best_log_predictive_likelihood = np.full(time_steps, np.nan, dtype=float)
    selected_hyperparameters = np.full((time_steps, model_index.shape[1]), np.nan, dtype=float)

    discounted_log_predictive_likelihood[0, :, :] = log_predictive_likelihood[0, :, np.newaxis]

    for time_index in range(1, time_steps):
        history = log_predictive_likelihood[1:time_index, :]
        for model_number in range(model_index.shape[0]):
            for alpha_number, alpha in enumerate(alpha_grid):
                weights = alpha ** np.arange(history.shape[0] - 1, -1, -1, dtype=float)
                if history.shape[0] == 0:
                    discounted_log_predictive_likelihood[time_index, model_number, alpha_number] = np.nanmean(
                        log_predictive_likelihood[: time_index + 1, model_number]
                    )
                else:
                    discounted_log_predictive_likelihood[time_index, model_number, alpha_number] = np.nansum(
                        history[:, model_number] * weights
                    )

        for alpha_number in range(alpha_grid.size):
            candidate_models = discounted_log_predictive_likelihood[time_index, restricted_index, alpha_number]
            winning_position = int(np.nanargmax(candidate_models))
            winning_model = restricted_index[winning_position]
            alpha_candidates[time_index, alpha_number] = winning_model
            log_scores[time_index, alpha_number] = log_predictive_likelihood[time_index, winning_model]

        cumulative_scores = np.nansum(log_scores[:time_index, :], axis=0)
        best_alpha_position = int(np.nanargmax(cumulative_scores)) if np.any(np.isfinite(cumulative_scores)) else 2
        selected_alpha[time_index] = alpha_grid[best_alpha_position]

        candidate_models = discounted_log_predictive_likelihood[time_index, restricted_index, best_alpha_position]
        winning_position = int(np.nanargmax(candidate_models))
        winning_model = restricted_index[winning_position]
        selected_model_index[time_index] = winning_model
        best_model_forecasts[time_index, :] = y_pred[time_index, :, winning_model]
        best_log_predictive_likelihood[time_index] = log_predictive_likelihood[time_index, winning_model]
        selected_hyperparameters[time_index, :] = model_index[winning_model, :]

    average_predictive_log_likelihood = float(np.nanmean(best_log_predictive_likelihood[burn_in:]))

    tracked_regressors = np.asarray([1, 2, 3, 4, 5, 6, 10], dtype=int) - 1
    number_included_regressors = np.full(time_steps, np.nan, dtype=float)
    regressor_inclusion_counts = np.full((time_steps, tracked_regressors.size), np.nan, dtype=float)
    for time_index in range(1, time_steps):
        inclusion_flags = selected_hyperparameters[time_index, tracked_regressors] > 0.0
        number_included_regressors[time_index] = np.sum(inclusion_flags)
        regressor_inclusion_counts[time_index, :] = inclusion_flags.astype(float)

    total_inclusion_counts = np.nansum(regressor_inclusion_counts, axis=0)
    return EvaluationResults(
        selected_model_index=selected_model_index,
        selected_alpha=selected_alpha,
        best_model_forecasts=best_model_forecasts,
        best_log_predictive_likelihood=best_log_predictive_likelihood,
        selected_hyperparameters=selected_hyperparameters,
        average_predictive_log_likelihood=average_predictive_log_likelihood,
        number_included_regressors=number_included_regressors,
        regressor_inclusion_counts=regressor_inclusion_counts,
        total_inclusion_counts=total_inclusion_counts,
    )
