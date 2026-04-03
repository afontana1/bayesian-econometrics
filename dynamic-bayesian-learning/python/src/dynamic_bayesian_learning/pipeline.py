"""Top-level pipeline that wires loading, estimation, and evaluation together."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ModelConfig
from .data import load_dataset
from .design_matrices import create_asset_specific_rhs, create_global_rhs, create_var_rhs, make_lag_matrix
from .evaluation import EvaluationResults, evaluate_models
from .filtering import FilterResults, estimate_models
from .model_index import construct_model_index


@dataclass(frozen=True)
class PipelineResults:
    """Top-level result bundle returned by `run_pipeline`."""
    model_index: np.ndarray
    filter_results: FilterResults
    evaluation_results: EvaluationResults


def run_pipeline(config: ModelConfig, *, base_dir: Path | None = None) -> PipelineResults:
    """Run the full Python port from raw data to final model-selection outputs."""
    dataset = load_dataset(config.resolved_data_dir(base_dir))
    original_time_steps, country_count = dataset.y.shape

    lagged_y_full = make_lag_matrix(dataset.y, config.lags)
    lagged_y = lagged_y_full[config.lags : original_time_steps, :]
    y = dataset.y[config.lags : original_time_steps, :]

    var_rhs, var_coefficient_count = create_var_rhs(lagged_y, country_count, config.lags, original_time_steps)
    predictor_group_count = dataset.asset_predictors.shape[1] // country_count
    asset_rhs, asset_coefficient_count = create_asset_specific_rhs(
        dataset.asset_predictors,
        country_count,
        original_time_steps,
        config.lags,
        predictor_group_count,
    )
    global_rhs, global_coefficient_count = create_global_rhs(dataset.global_predictors, country_count, original_time_steps, config.lags)
    stacked_rhs = np.hstack([var_rhs, asset_rhs, global_rhs])

    model_index = construct_model_index(config.hyperparameters.as_arrays())
    filter_results = estimate_models(
        y=y,
        stacked_rhs=stacked_rhs,
        lagged_y=lagged_y,
        model_index=model_index,
        country_count=country_count,
        lags=config.lags,
        var_coefficient_count=var_coefficient_count,
        asset_coefficient_count=asset_coefficient_count,
        global_coefficient_count=global_coefficient_count,
        asset_predictors=dataset.asset_predictors,
        global_predictors=dataset.global_predictors,
        state_covariance_scale=config.state_covariance_scale,
    )
    evaluation_results = evaluate_models(
        model_index=model_index,
        y_pred=filter_results.y_pred,
        log_predictive_likelihood=filter_results.log_predictive_likelihood,
        alpha_grid=np.asarray(config.alpha_grid, dtype=float),
        burn_in=config.burn_in,
        country_count=country_count,
    )
    return PipelineResults(
        model_index=model_index,
        filter_results=filter_results,
        evaluation_results=evaluation_results,
    )
