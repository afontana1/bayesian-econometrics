from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


Array = np.ndarray


@dataclass(slots=True)
class Dataset:
    """In-memory dataset with optional feature names and index."""

    features: Array
    target: Array
    feature_names: list[str] = field(default_factory=list)
    index: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ForecastObservation:
    origin: Any
    actual: float
    prediction: float
    absolute_error: float
    squared_error: float


@dataclass(slots=True)
class ForecastReport:
    observations: list[ForecastObservation]

    @property
    def msfe(self) -> float:
        return float(np.mean([obs.squared_error for obs in self.observations]))

    @property
    def mafe(self) -> float:
        return float(np.mean([obs.absolute_error for obs in self.observations]))


@dataclass(slots=True)
class FitSummary:
    estimator_name: str
    coefficients: Array
    variance: Array | float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
