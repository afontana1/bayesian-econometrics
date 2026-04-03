"""Prior construction for the time-varying Bayesian VAR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PriorState:
    """Initial Bayesian state used by the recursive filter."""
    beta_mean: np.ndarray
    beta_covariance: np.ndarray
    n: float
    scale_matrix: np.ndarray
    k_inv: float
    lambda_cholesky_inverse: np.ndarray


def build_prior_state(
    y: np.ndarray,
    lagged_y: np.ndarray,
    model_index: np.ndarray,
    model_number: int,
    country_count: int,
    lags: int,
    base_var_coefficient_count: int,
    asset_coefficient_count: int,
    global_coefficient_count: int,
    asset_predictors: np.ndarray,
    global_predictors: np.ndarray,
    lambda_value: float,
    delta_value: float,
) -> PriorState:
    """Build the initial state implied by the Minnesota prior and discount factors."""
    beta_mean, beta_covariance, sigma_0 = build_minnesota_prior(
        y=y,
        lagged_y=lagged_y,
        model_index=model_index,
        model_number=model_number,
        country_count=country_count,
        lags=lags,
        base_var_coefficient_count=base_var_coefficient_count,
        asset_coefficient_count=asset_coefficient_count,
        global_coefficient_count=global_coefficient_count,
        asset_predictors=asset_predictors,
        global_predictors=global_predictors,
    )

    n = 1.0 / (1.0 - delta_value)
    k = (delta_value * (1.0 - country_count) + country_count) / (delta_value * (2.0 - country_count) + country_count - 1.0)
    lambda_diagonal = np.full(beta_covariance.shape[0], lambda_value, dtype=float)
    lambda_cholesky_inverse = np.linalg.cholesky(np.diag(1.0 / lambda_diagonal))

    return PriorState(
        beta_mean=beta_mean,
        beta_covariance=beta_covariance,
        n=n,
        scale_matrix=sigma_0.copy(),
        k_inv=1.0 / k,
        lambda_cholesky_inverse=lambda_cholesky_inverse,
    )


def build_minnesota_prior(
    y: np.ndarray,
    lagged_y: np.ndarray,
    model_index: np.ndarray,
    model_number: int,
    country_count: int,
    lags: int,
    base_var_coefficient_count: int,
    asset_coefficient_count: int,
    global_coefficient_count: int,
    asset_predictors: np.ndarray,
    global_predictors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct the prior mean, prior covariance, and initial covariance scale matrix.

    The implementation stays close to the MATLAB code:
    - prior means are zero,
    - endogenous lag variances use a Minnesota structure,
    - asset-specific and global exogenous predictors get separate diagonal blocks.
    """
    gamma = model_index[model_number, :]
    gamma_1, gamma_2, gamma_3, gamma_4, gamma_5, gamma_6, gamma_7, gamma_8, gamma_9, gamma_10, gamma_11, gamma_12 = gamma[:12]

    asset_rows_per_equation = asset_coefficient_count // country_count
    global_rows_per_equation = global_coefficient_count // country_count

    prior_mean_matrix = np.vstack(
        [
            np.zeros((1, country_count), dtype=float),
            np.zeros((country_count, country_count), dtype=float),
            np.zeros(((lags - 1) * country_count, country_count), dtype=float),
            np.zeros((asset_rows_per_equation, country_count), dtype=float),
            np.zeros((global_rows_per_equation, country_count), dtype=float),
        ]
    ).T
    beta_mean = prior_mean_matrix.reshape(-1, order="F")

    sigma_sq = np.zeros(country_count, dtype=float)
    time_steps = y.shape[0]
    for equation in range(country_count):
        x_i = np.hstack([np.ones((time_steps, 1), dtype=float), lagged_y[:, equation::country_count]])
        y_i = y[:, equation]
        alpha_i, *_ = np.linalg.lstsq(x_i, y_i, rcond=None)
        residuals = y_i - x_i @ alpha_i
        sigma_sq[equation] = (residuals.T @ residuals) / (time_steps - lags + 1)

    base_prior_variance = np.zeros((base_var_coefficient_count // country_count, country_count), dtype=float)
    for equation in range(country_count):
        base_prior_variance[0, equation] = gamma_1 * sigma_sq[equation]

    for response in range(country_count):
        for predictor in range(country_count):
            for lag in range(1, lags + 1):
                row = 1 + response + (lag - 1) * country_count
                if response == predictor:
                    base_prior_variance[row, predictor] = gamma_2 / (lag**2)
                else:
                    base_prior_variance[row, predictor] = (gamma_3 * sigma_sq[response]) / (sigma_sq[predictor] * (lag**2))

    base_covariance = np.diag(base_prior_variance.T.reshape(-1, order="F"))

    asset_variances = np.zeros((country_count, asset_rows_per_equation // country_count), dtype=float)
    for country in range(country_count):
        for predictor_group in range(asset_rows_per_equation // country_count):
            asset_variances[country, predictor_group] = np.var(
                asset_predictors[:, country + predictor_group * country_count],
                ddof=1,
            )

    asset_diagonal = np.zeros(asset_coefficient_count, dtype=float)
    own_asset_gammas = [gamma_4, gamma_5, gamma_6, gamma_7, gamma_8]
    asset_group_count = asset_coefficient_count // (country_count**2)
    for predictor_group in range(asset_group_count):
        block = np.zeros((country_count, country_count), dtype=float)
        for response in range(country_count):
            for predictor in range(country_count):
                if response == predictor:
                    block[response, predictor] = own_asset_gammas[predictor_group] * asset_variances[response, predictor_group]
                else:
                    denominator = asset_variances[predictor, predictor_group]
                    if denominator != 0.0:
                        block[response, predictor] = gamma_9 * asset_variances[response, predictor_group] / denominator
        asset_diagonal[predictor_group * (country_count**2) : (predictor_group + 1) * (country_count**2)] = block.T.reshape(-1, order="F")
    asset_covariance = np.diag(asset_diagonal)

    global_variances = np.zeros(global_rows_per_equation, dtype=float)
    for predictor_group in range(global_rows_per_equation):
        global_variances[predictor_group] = np.var(global_predictors[:, predictor_group], ddof=1)

    global_diagonal = np.zeros(global_coefficient_count, dtype=float)
    global_gammas = [gamma_10, gamma_11, gamma_12]
    for predictor_group in range(global_rows_per_equation):
        for coefficient_index in range(predictor_group, global_coefficient_count, global_rows_per_equation):
            global_diagonal[coefficient_index] = global_gammas[predictor_group] * global_variances[predictor_group]
    global_covariance = np.diag(global_diagonal)

    upper = np.block(
        [
            [base_covariance, np.zeros((base_covariance.shape[0], asset_covariance.shape[0]), dtype=float)],
            [np.zeros((asset_covariance.shape[0], base_covariance.shape[0]), dtype=float), asset_covariance],
        ]
    )
    full_covariance = np.block(
        [
            [upper, np.zeros((upper.shape[0], global_covariance.shape[0]), dtype=float)],
            [np.zeros((global_covariance.shape[0], upper.shape[1]), dtype=float), global_covariance],
        ]
    )

    sigma_0 = np.diag(sigma_sq)
    return beta_mean, full_covariance, sigma_0
