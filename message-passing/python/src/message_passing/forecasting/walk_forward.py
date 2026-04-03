from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..estimators.base import LinearEstimator
from ..types import Array, ForecastObservation, ForecastReport


@dataclass(slots=True)
class WalkForwardSpecification:
    initial_window: int
    horizon: int = 1
    rolling_window: int | None = None


@dataclass(slots=True)
class WalkForwardForecaster:
    estimator_factory: Callable[[], LinearEstimator]
    specification: WalkForwardSpecification

    def run(self, features: Array, target: Array) -> ForecastReport:
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float).reshape(-1)
        spec = self.specification
        observations: list[ForecastObservation] = []

        for stop in range(spec.initial_window, len(y) - spec.horizon + 1):
            start = 0 if spec.rolling_window is None else max(0, stop - spec.rolling_window)
            train_x = x[start:stop]
            train_y = y[start:stop]
            test_x = x[stop : stop + 1]
            actual = float(y[stop + spec.horizon - 1])

            estimator = self.estimator_factory()
            estimator.fit(train_x, train_y)
            prediction = float(estimator.predict(test_x)[0])

            observations.append(
                ForecastObservation(
                    origin=stop,
                    actual=actual,
                    prediction=prediction,
                    absolute_error=abs(prediction - actual),
                    squared_error=(prediction - actual) ** 2,
                )
            )

        return ForecastReport(observations=observations)
