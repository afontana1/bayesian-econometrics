from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..estimators.base import LinearEstimator
from ..experiments.monte_carlo import MonteCarloConfig, MonteCarloRegressionExperiment
from ..features.factors import FactorExtractor
from ..forecasting.walk_forward import WalkForwardForecaster, WalkForwardSpecification
from ..preprocessing.transforms import MacroDataTransformer, StandardScaler


@dataclass(slots=True)
class ModelerAPI:
    """Composable lower-level services for custom model development."""

    transformer: MacroDataTransformer = field(default_factory=MacroDataTransformer)

    def make_factor_extractor(self, n_factors: int) -> FactorExtractor:
        return FactorExtractor(n_factors=n_factors)

    def make_scaler(self) -> StandardScaler:
        return StandardScaler()

    def run_custom_monte_carlo(
        self,
        estimators: dict[str, Callable[[], LinearEstimator]],
        config: MonteCarloConfig | None = None,
    ) -> dict[str, dict[str, float]]:
        experiment = MonteCarloRegressionExperiment(config or MonteCarloConfig())
        return experiment.run(estimators)

    def make_walk_forward_engine(
        self,
        estimator_factory: Callable[[], LinearEstimator],
        initial_window: int,
        horizon: int = 1,
        rolling_window: int | None = None,
    ) -> WalkForwardForecaster:
        return WalkForwardForecaster(
            estimator_factory=estimator_factory,
            specification=WalkForwardSpecification(
                initial_window=initial_window,
                horizon=horizon,
                rolling_window=rolling_window,
            ),
        )

    def standardized_factors(self, features: np.ndarray, n_factors: int) -> np.ndarray:
        scaled = self.make_scaler().fit_transform(features)
        return self.make_factor_extractor(n_factors=n_factors).fit_transform(scaled)
