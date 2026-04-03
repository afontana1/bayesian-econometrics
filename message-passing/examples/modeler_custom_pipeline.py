from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python" / "src"))

from message_passing import ModelerAPI
from message_passing.estimators import AMPSparseBayesRegressor, OrdinaryLeastSquaresRegressor
from message_passing.experiments import MonteCarloConfig


def main() -> None:
    api = ModelerAPI()
    rng = np.random.default_rng(0)

    raw_features = rng.normal(size=(220, 30))
    factors = api.standardized_factors(raw_features, n_factors=4)
    target = 2.0 * factors[:, 0] - 0.5 * factors[:, 1] + 0.15 * rng.normal(size=220)

    engine = api.make_walk_forward_engine(
        estimator_factory=AMPSparseBayesRegressor,
        initial_window=120,
        horizon=1,
        rolling_window=100,
    )
    report = engine.run(factors, target)
    print("Custom walk-forward engine")
    print(f"  msfe: {report.msfe:.6f}")
    print(f"  mafe: {report.mafe:.6f}")

    comparison = api.run_custom_monte_carlo(
        estimators={
            "ols": OrdinaryLeastSquaresRegressor,
            "amp_sbl": AMPSparseBayesRegressor,
        },
        config=MonteCarloConfig(
            n_simulations=2,
            n_observations=75,
            n_predictors=20,
            n_relevant=4,
            random_state=11,
        ),
    )
    print("\nCustom Monte Carlo comparison")
    for name, metrics in comparison.items():
        print(f"  {name}: {metrics}")


if __name__ == "__main__":
    main()
