from __future__ import annotations

"""Protocol and abstract base definitions for library components."""

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np

from .results import EstimationResult, ForecastResult


class SupportsEstimate(Protocol):
    """Protocol for objects that estimate a model from a panel time series."""

    def fit(self, y: np.ndarray) -> EstimationResult: ...


class SupportsForecast(Protocol):
    """Protocol for objects that produce forecasts from estimation output."""

    def forecast(self, y: np.ndarray, estimation: EstimationResult) -> ForecastResult: ...


class PanelVAREstimator(ABC):
    """Abstract estimator interface used by experiments and higher-level services."""

    @abstractmethod
    def fit(self, y: np.ndarray) -> EstimationResult:
        raise NotImplementedError
