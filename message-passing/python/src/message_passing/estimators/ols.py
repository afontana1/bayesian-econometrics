from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import Array, FitSummary
from .base import LinearEstimator


@dataclass(slots=True)
class OrdinaryLeastSquaresRegressor(LinearEstimator):
    coefficients_: Array | None = None
    sigma2_: float | None = None
    name: str = field(default="ols", init=False)

    def fit(self, features: Array, target: Array) -> "OrdinaryLeastSquaresRegressor":
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float).reshape(-1)
        beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        residuals = y - x @ beta
        dof = max(len(y) - x.shape[1], 1)
        self.coefficients_ = beta
        self.sigma2_ = float((residuals @ residuals) / dof)
        return self

    def predict(self, features: Array) -> Array:
        if self.coefficients_ is None:
            raise ValueError("Estimator must be fit before prediction.")
        return np.asarray(features, dtype=float) @ self.coefficients_

    def summary(self) -> FitSummary:
        if self.coefficients_ is None:
            raise ValueError("Estimator must be fit before summary.")
        return FitSummary(
            estimator_name=self.name,
            coefficients=self.coefficients_,
            variance=self.sigma2_,
        )
