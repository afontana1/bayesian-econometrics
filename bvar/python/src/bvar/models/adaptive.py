"""Analyst-facing orchestration for recursive adaptive BVAR forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bvar.config import AdaptiveShrinkageConfig, ForecastExperimentConfig, MinnesotaPriorConfig
from bvar.interfaces import LoadedDataset
from bvar.metrics import forecast_statistics
from bvar.models.ssbcvar import SSBCVARModel
from bvar.utils import select_default_theta


@dataclass(frozen=True)
class AdaptiveModelResult:
    """Stores all recursive outputs for one adaptive BVAR model."""

    name: str
    forecast_mean: np.ndarray
    msfe: np.ndarray
    msfe_all: np.ndarray
    predictive_likelihood: np.ndarray
    beta: np.ndarray
    sigma: np.ndarray
    pip_beta: np.ndarray
    pip_covariance: np.ndarray


@dataclass(frozen=True)
class AdaptiveExperimentResult:
    """Aggregates recursive results across multiple models."""

    dates: pd.DatetimeIndex
    series_names: list[str]
    model_results: list[AdaptiveModelResult]


class AdaptiveForecastExperiment:
    """Run recursive pseudo out-of-sample experiments across a suite of models."""

    def __init__(self, models: list[SSBCVARModel], config: ForecastExperimentConfig):
        self.models = models
        self.config = config

    def run(self, dataset: LoadedDataset) -> AdaptiveExperimentResult:
        """Execute recursive forecasting for the supplied dataset."""

        y = dataset.values
        horizon = self.config.horizon
        start_date = pd.Timestamp(self.config.forecast_start_date)
        matching = np.flatnonzero(dataset.dates >= start_date)
        if matching.size == 0:
            raise ValueError(f"Forecast start date {start_date.date()} was not found in the dataset window.")
        threshold = int(matching[0])

        n_eval = len(self.config.series_to_evaluate)
        n_series = y.shape[1]
        n_coefficients = n_series * self.config.lags + 1
        n_iterations = (y.shape[0] - horizon) - threshold

        results = []
        for model in self.models:
            forecast_mean = np.full((n_iterations, horizon, n_series), np.nan)
            msfe = np.full((n_iterations, horizon, n_eval), np.nan)
            msfe_all = np.full((n_iterations, horizon, n_series), np.nan)
            predictive_likelihood = np.full((n_iterations, horizon, n_eval), np.nan)
            beta = np.full((n_iterations, n_coefficients, n_series), np.nan)
            sigma = np.full((n_iterations, n_series, n_series), np.nan)
            pip_beta = np.full((n_iterations, n_coefficients, n_series), np.nan)
            pip_covariance = np.full((n_iterations, n_series, n_series), np.nan)

            for offset, irep in enumerate(range(threshold, y.shape[0] - horizon)):
                fitted = model.fit(y[:irep, :])
                draws = model.forecast(fitted, horizon=horizon, ndraws=self.config.ndraws)
                stats = forecast_statistics(
                    actual=y[irep : irep + horizon, :],
                    forecast_draws=draws,
                    series_to_evaluate=self.config.series_to_evaluate,
                )
                forecast_mean[offset, :, :] = stats["forecast_mean"]
                msfe[offset, :, :] = stats["msfe"]
                msfe_all[offset, :, :] = stats["msfe_all"]
                predictive_likelihood[offset, :, :] = stats["predictive_likelihood"]
                beta[offset, :, :] = fitted.beta
                sigma[offset, :, :] = fitted.sigma
                pip_beta[offset, :, :] = fitted.pip_beta
                pip_covariance[offset, :, :] = fitted.pip_covariance

            results.append(
                AdaptiveModelResult(
                    name=model.name,
                    forecast_mean=forecast_mean,
                    msfe=msfe,
                    msfe_all=msfe_all,
                    predictive_likelihood=predictive_likelihood,
                    beta=beta,
                    sigma=sigma,
                    pip_beta=pip_beta,
                    pip_covariance=pip_covariance,
                )
            )

        forecast_dates = dataset.dates[threshold : y.shape[0] - horizon]
        return AdaptiveExperimentResult(dates=forecast_dates, series_names=dataset.series_names, model_results=results)


def build_default_adaptive_suite(lags: int, n_series: int, standardize: bool = True) -> list[SSBCVARModel]:
    """Create the three adaptive BVAR variants mirrored from the MATLAB driver."""

    theta = select_default_theta(n_series)
    minnesota = MinnesotaPriorConfig(delta=0.9, lambda_value=0.1, theta=theta, prior_variance=10.0)
    common_kwargs = {"lags": lags, "minnesota_config": minnesota, "standardize": standardize}

    return [
        SSBCVARModel(
            name="SSBCVAR-NJeffreys-MinnesotaMoments",
            adaptive_config=AdaptiveShrinkageConfig(coefficient_prior_code=4, hyperprior_mode=1),
            **common_kwargs,
        ),
        SSBCVARModel(
            name="SSBCVAR-SpikeAndSlab-MinnesotaMoments",
            adaptive_config=AdaptiveShrinkageConfig(coefficient_prior_code=2, hyperprior_mode=1, lambda_override=0.1),
            **common_kwargs,
        ),
        SSBCVARModel(
            name="SSBCVAR-NormalGamma-MinnesotaMoments",
            adaptive_config=AdaptiveShrinkageConfig(coefficient_prior_code=6, hyperprior_mode=1),
            **common_kwargs,
        ),
    ]
