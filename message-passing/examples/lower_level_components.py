from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python" / "src"))

from message_passing.estimators import SSVSRegressor
from message_passing.features import FactorExtractor, lag_matrix
from message_passing.preprocessing import MacroDataTransformer, StandardScaler


def main() -> None:
    rng = np.random.default_rng(3)
    transformer = MacroDataTransformer()

    price_level = np.exp(np.linspace(4.0, 4.4, 140) + 0.03 * rng.normal(size=140))
    log_growth = transformer.transform_series(price_level, code=5)
    cleaned_growth = transformer.winsorize_outliers(log_growth)

    panel = np.column_stack(
        [
            cleaned_growth,
            np.roll(cleaned_growth, 1),
            np.roll(cleaned_growth, 2),
            rng.normal(scale=0.02, size=140),
            rng.normal(scale=0.02, size=140),
        ]
    )

    valid_rows = ~np.isnan(panel).any(axis=1)
    panel = panel[valid_rows]

    scaled = StandardScaler().fit_transform(panel)
    factors = FactorExtractor(n_factors=2).fit_transform(scaled)
    lags = lag_matrix(factors, n_lags=2)

    design = np.column_stack([factors, lags])
    target = 1.2 * factors[:, 0] - 0.6 * factors[:, 1] + 0.05 * rng.normal(size=len(factors))

    valid_rows = ~np.isnan(design).any(axis=1)
    design = design[valid_rows]
    target = target[valid_rows]

    estimator = SSVSRegressor(n_draws=150, n_burn=75, random_state=5).fit(design, target)
    summary = estimator.summary()
    predictions = estimator.predict(design[:3])

    print("Lower-level pipeline")
    print(f"  design shape: {design.shape}")
    print(f"  estimator: {summary.estimator_name}")
    print(f"  sigma2: {summary.diagnostics['sigma2']:.6f}")
    print(f"  first coefficients: {summary.coefficients[:4]}")
    print(f"  first predictions: {predictions}")


if __name__ == "__main__":
    main()
