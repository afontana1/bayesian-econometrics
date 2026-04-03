"""Minimal example: generate data and fit one Bayesian regression model."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from linear_regression import (
    BayesianRegressionSampler,
    MCMCConfig,
    PriorKind,
    RegressionGeneratorOptions,
    generate_regression_data,
)


def main() -> None:
    rng = np.random.default_rng(123)

    data = generate_regression_data(
        n=200,
        p=8,
        options=RegressionGeneratorOptions(
            sparse=True,
            q=0.2,
            sigma=0.25,
            preserve_matlab_single_signal=False,
        ),
        rng=rng,
    )

    sampler = BayesianRegressionSampler(
        prior_kind=PriorKind.BAYESIAN_LASSO,
        config=MCMCConfig(nsave=250, nburn=250, progress_every=100),
        rng=np.random.default_rng(456),
    )
    posterior = sampler.sample(data.y, data.x)

    print("True beta:")
    print(data.beta_true)
    print("\nPosterior mean beta:")
    print(np.mean(posterior.beta_draws, axis=0))
    print("\nPosterior mean sigma^2:")
    print(float(np.mean(posterior.sigma2_draws)))


if __name__ == "__main__":
    main()
