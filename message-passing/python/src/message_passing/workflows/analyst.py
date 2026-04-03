from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..estimators.amp import AMPSparseBayesRegressor, AMPSpikeSlabRegressor
from ..estimators.ols import OrdinaryLeastSquaresRegressor
from ..estimators.ssvs import SSVSRegressor
from ..experiments.monte_carlo import MonteCarloConfig, MonteCarloRegressionExperiment
from ..forecasting.walk_forward import WalkForwardForecaster, WalkForwardSpecification
from ..types import ForecastReport


@dataclass(slots=True)
class AnalystAPI:
    """Opinionated high-level workflows for common analyst tasks."""

    def compare_regression_estimators(
        self,
        config: MonteCarloConfig | None = None,
    ) -> dict[str, dict[str, float]]:
        experiment = MonteCarloRegressionExperiment(config or MonteCarloConfig())
        return experiment.run(
            {
                "ols": OrdinaryLeastSquaresRegressor,
                "amp_sbl": AMPSparseBayesRegressor,
                "amp_spike_slab": AMPSpikeSlabRegressor,
                "ssvs": SSVSRegressor,
            }
        )

    def load_macro_panel(self, excel_path: str | Path):
        from ..data.loaders import ExcelMacroDataLoader

        loader = ExcelMacroDataLoader(Path(excel_path))
        return loader.load_numeric_panel()

    def walk_forward_forecast(
        self,
        features: np.ndarray,
        target: np.ndarray,
        estimator_name: str = "amp_sbl",
        initial_window: int = 100,
        horizon: int = 1,
        rolling_window: int | None = None,
    ) -> ForecastReport:
        estimators = {
            "ols": OrdinaryLeastSquaresRegressor,
            "amp_sbl": AMPSparseBayesRegressor,
            "amp_spike_slab": AMPSpikeSlabRegressor,
            "ssvs": SSVSRegressor,
        }
        factory = estimators[estimator_name]
        engine = WalkForwardForecaster(
            estimator_factory=factory,
            specification=WalkForwardSpecification(
                initial_window=initial_window,
                horizon=horizon,
                rolling_window=rolling_window,
            ),
        )
        return engine.run(features, target)
