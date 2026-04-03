from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Array, FitSummary


class LinearEstimator(ABC):
    """Stable contract for any linear econometric estimator."""

    @abstractmethod
    def fit(self, features: Array, target: Array) -> "LinearEstimator":
        raise NotImplementedError

    @abstractmethod
    def predict(self, features: Array) -> Array:
        raise NotImplementedError

    @abstractmethod
    def summary(self) -> FitSummary:
        raise NotImplementedError
