"""Abstract interfaces used by the reusable modeling layer."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .results import TvpVarResult


class BayesianTimeVaryingModel(ABC):
    """Common fit contract for reusable time-varying Bayesian estimators."""

    @abstractmethod
    def fit(self, y: np.ndarray, labels: np.ndarray | None = None) -> TvpVarResult:
        """Estimate the model on a `T x p` observation matrix."""

