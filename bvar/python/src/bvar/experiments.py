"""Generic forecasting experiment orchestration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bvar.config import ForecastExperimentConfig
from bvar.interfaces import BayesianForecaster, LoadedDataset
from bvar.metrics import forecast_statistics


@dataclass(frozen=True)
class RecursiveModelResult:
    """Forecast and posterior summaries for one model in a recursive exercise."""

    name: str
    forecast_mean: np.ndarray
    msfe: np.ndarray
    msfe_all: np.ndarray
    predictive_likelihood: np.ndarray
    posterior: dict[str, np.ndarray]


@dataclass(frozen=True)
class RecursiveExperimentResult:
    """Container returned by the generic recursive forecasting runner."""

    dates: pd.DatetimeIndex
    series_names: list[str]
    model_results: list[RecursiveModelResult]


class RecursiveForecastExperiment:
    """Run recursive pseudo out-of-sample forecasts for any forecaster interface."""

    def __init__(self, models: list[BayesianForecaster], config: ForecastExperimentConfig):
        self.models = models
        self.config = config

    def run(self, dataset: LoadedDataset) -> RecursiveExperimentResult:
        """Evaluate all configured models on the supplied dataset."""

        y = dataset.values
        horizon = self.config.horizon
        start_date = pd.Timestamp(self.config.forecast_start_date)
        matching = np.flatnonzero(dataset.dates >= start_date)
        if matching.size == 0:
            raise ValueError(f"Forecast start date {start_date.date()} was not found in the dataset window.")
        threshold = int(matching[0])

        n_eval = len(self.config.series_to_evaluate)
        n_series = y.shape[1]
        n_iterations = (y.shape[0] - horizon) - threshold

        model_results: list[RecursiveModelResult] = []
        for model in self.models:
            forecast_mean = np.full((n_iterations, horizon, n_series), np.nan)
            msfe = np.full((n_iterations, horizon, n_eval), np.nan)
            msfe_all = np.full((n_iterations, horizon, n_series), np.nan)
            predictive_likelihood = np.full((n_iterations, horizon, n_eval), np.nan)
            posterior: dict[str, list[np.ndarray]] = {}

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

                extras = getattr(fitted, "__dict__", {})
                for key, value in extras.items():
                    if isinstance(value, np.ndarray):
                        posterior.setdefault(key, []).append(value)

            stacked_posterior = {key: np.stack(values, axis=0) for key, values in posterior.items()}
            model_results.append(
                RecursiveModelResult(
                    name=getattr(model, "name", model.__class__.__name__),
                    forecast_mean=forecast_mean,
                    msfe=msfe,
                    msfe_all=msfe_all,
                    predictive_likelihood=predictive_likelihood,
                    posterior=stacked_posterior,
                )
            )

        return RecursiveExperimentResult(
            dates=dataset.dates[threshold : y.shape[0] - horizon],
            series_names=dataset.series_names,
            model_results=model_results,
        )
