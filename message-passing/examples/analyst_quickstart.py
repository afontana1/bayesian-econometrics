from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python" / "src"))

from message_passing import AnalystAPI
from message_passing.experiments import MonteCarloConfig


def main() -> None:
    api = AnalystAPI()

    comparison = api.compare_regression_estimators(
        MonteCarloConfig(
            n_simulations=3,
            n_observations=60,
            n_predictors=25,
            n_relevant=3,
            random_state=7,
        )
    )
    print("Monte Carlo estimator comparison")
    for name, metrics in comparison.items():
        print(f"  {name}: {metrics}")

    rng = np.random.default_rng(42)
    features = rng.normal(size=(160, 12))
    target = 1.5 * features[:, 0] - 0.8 * features[:, 3] + 0.2 * rng.normal(size=160)

    report = api.walk_forward_forecast(
        features=features,
        target=target,
        estimator_name="amp_sbl",
        initial_window=100,
        horizon=1,
        rolling_window=80,
    )
    print("\nWalk-forward forecast")
    print(f"  observations: {len(report.observations)}")
    print(f"  msfe: {report.msfe:.6f}")
    print(f"  mafe: {report.mafe:.6f}")
    print(f"  first prediction: {report.observations[0].prediction:.6f}")


if __name__ == "__main__":
    main()
