"""Kalman-style recursive estimation for each candidate model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg import multivariate_normal_logpdf, nearest_spd
from .priors import build_prior_state


@dataclass(frozen=True)
class FilterResults:
    """Outputs from the recursive estimation stage for all models."""
    beta_pred: np.ndarray
    beta_update: np.ndarray
    y_pred: np.ndarray
    errors: np.ndarray
    scale_matrices: np.ndarray
    sigma_matrices: np.ndarray
    predictive_covariances: np.ndarray
    log_predictive_likelihood: np.ndarray


def estimate_models(
    y: np.ndarray,
    stacked_rhs: np.ndarray,
    lagged_y: np.ndarray,
    model_index: np.ndarray,
    country_count: int,
    lags: int,
    var_coefficient_count: int,
    asset_coefficient_count: int,
    global_coefficient_count: int,
    asset_predictors: np.ndarray,
    global_predictors: np.ndarray,
    state_covariance_scale: float,
) -> FilterResults:
    """Estimate every candidate model over time.

    This is the core translation of the MATLAB estimation loop:
    for each hyperparameter configuration, recursively predict coefficients,
    score one-step-ahead forecasts, and update the state with a Kalman gain.
    """
    time_steps = y.shape[0]
    model_count = model_index.shape[0]
    coefficient_count = var_coefficient_count + asset_coefficient_count + global_coefficient_count

    beta_pred = np.zeros((coefficient_count, time_steps, model_count), dtype=float)
    beta_update = np.zeros((coefficient_count, time_steps, model_count), dtype=float)
    y_pred = np.zeros((time_steps, country_count, model_count), dtype=float)
    errors = np.zeros((country_count, time_steps, model_count), dtype=float)
    scale_matrices = np.zeros((country_count, country_count, time_steps, model_count), dtype=float)
    sigma_matrices = np.zeros((country_count, country_count, time_steps, model_count), dtype=float)
    predictive_covariances = np.zeros((country_count, country_count, time_steps, model_count), dtype=float)
    log_predictive_likelihood = np.zeros((time_steps, model_count), dtype=float)

    for model_number in range(model_count):
        delta_value = model_index[model_number, -3]
        lambda_value = model_index[model_number, -2]
        prior = build_prior_state(
            y=y,
            lagged_y=lagged_y,
            model_index=model_index,
            model_number=model_number,
            country_count=country_count,
            lags=lags,
            base_var_coefficient_count=var_coefficient_count,
            asset_coefficient_count=asset_coefficient_count,
            global_coefficient_count=global_coefficient_count,
            asset_predictors=asset_predictors,
            global_predictors=global_predictors,
            lambda_value=lambda_value,
            delta_value=delta_value,
        )

        current_covariance = None
        for time_index in range(time_steps):
            design_block = stacked_rhs[time_index * country_count : (time_index + 1) * country_count, :]

            if time_index == 0:
                beta_pred[:, time_index, model_number] = prior.beta_mean
                predicted_covariance = state_covariance_scale * prior.beta_covariance
                predictive_covariances[:, :, time_index, model_number] = nearest_spd(
                    design_block @ predicted_covariance @ design_block.T + (prior.scale_matrix / (prior.n + country_count - 1.0))
                )
            else:
                beta_pred[:, time_index, model_number] = beta_update[:, time_index - 1, model_number]
                predicted_covariance = prior.lambda_cholesky_inverse @ current_covariance @ prior.lambda_cholesky_inverse
                predictive_covariances[:, :, time_index, model_number] = nearest_spd(
                    (design_block @ predicted_covariance @ design_block.T + scale_matrices[:, :, time_index - 1, model_number])
                    / (prior.n + country_count - 1.0)
                )

            y_pred[time_index, :, model_number] = design_block @ beta_pred[:, time_index, model_number]
            errors[:, time_index, model_number] = y[time_index, :] - y_pred[time_index, :, model_number]

            scaled_covariance = nearest_spd(
                predictive_covariances[:, :, time_index, model_number] * delta_value * prior.n / (delta_value * prior.n - 2.0)
            )
            log_predictive_likelihood[time_index, model_number] = multivariate_normal_logpdf(
                observation=y[time_index, :],
                mean=y_pred[time_index, :, model_number],
                covariance=scaled_covariance,
            )

            outer_error = np.outer(errors[:, time_index, model_number], errors[:, time_index, model_number])
            if time_index == 0:
                updated_scale = prior.k_inv * prior.scale_matrix + outer_error + design_block @ predicted_covariance @ design_block.T
            else:
                updated_scale = (
                    prior.k_inv * scale_matrices[:, :, time_index - 1, model_number]
                    + outer_error
                    + design_block @ predicted_covariance @ design_block.T
                )

            scale_matrices[:, :, time_index, model_number] = nearest_spd(updated_scale)
            sigma_matrices[:, :, time_index, model_number] = nearest_spd(scale_matrices[:, :, time_index, model_number]) / (
                prior.n + country_count - 1.0
            )

            rx = predicted_covariance @ design_block.T
            q_matrix = sigma_matrices[:, :, time_index, model_number] + design_block @ rx
            kalman_gain = np.linalg.solve(q_matrix.T, rx.T).T
            beta_update[:, time_index, model_number] = beta_pred[:, time_index, model_number] + kalman_gain @ errors[:, time_index, model_number]
            current_covariance = predicted_covariance - kalman_gain @ (design_block @ predicted_covariance)

    return FilterResults(
        beta_pred=beta_pred,
        beta_update=beta_update,
        y_pred=y_pred,
        errors=errors,
        scale_matrices=scale_matrices,
        sigma_matrices=sigma_matrices,
        predictive_covariances=predictive_covariances,
        log_predictive_likelihood=log_predictive_likelihood,
    )
