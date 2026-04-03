"""Shared interfaces used by the library."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LoadedDataset:
    """Represents a transformed panel ready for modeling."""

    values: np.ndarray
    series_names: list[str]
    dates: pd.DatetimeIndex
    transform_codes: np.ndarray


class DatasetLoader(ABC):
    """Abstraction for reusable dataset loaders."""

    @abstractmethod
    def load(self) -> LoadedDataset:
        """Load and transform a dataset."""


class BayesianForecaster(ABC):
    """Abstraction for Bayesian time-series models that support forecasting."""

    @abstractmethod
    def fit(self, y: np.ndarray):
        """Estimate posterior quantities from observed data."""

    @abstractmethod
    def forecast(self, fitted_model, horizon: int, ndraws: int) -> np.ndarray:
        """Produce forecast paths with shape ``(ndraws, horizon, n_series)``."""
