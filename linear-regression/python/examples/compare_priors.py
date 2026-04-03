"""Compare posterior summaries across all supported priors."""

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
    seed = 321
    rng = np.random.default_rng(seed)
    data = generate_regression_data(
        n=150,
        p=6,
        options=RegressionGeneratorOptions(
            sparse=True,
            q=0.25,
            sigma=0.1,
            preserve_matlab_single_signal=True,
        ),
        rng=rng,
    )

    config = MCMCConfig(nsave=150, nburn=150, progress_every=100)

    print("Prior comparison")
    print("================")
    print(f"True beta: {np.array2string(data.beta_true, precision=3)}")
    print(f"True sigma^2: {float(np.mean(np.atleast_1d(data.sigma2_true))):.4f}\n")

    for prior_kind in PriorKind:
        sampler = BayesianRegressionSampler(
            prior_kind=prior_kind,
            config=config,
            rng=np.random.default_rng(seed + int(prior_kind)),
        )
        posterior = sampler.sample(data.y, data.x)
        beta_mean = np.mean(posterior.beta_draws, axis=0)
        sigma2_mean = float(np.mean(posterior.sigma2_draws))
        line = f"{prior_kind.name:<18} sigma^2={sigma2_mean:>8.4f} beta={np.array2string(beta_mean, precision=3)}"
        print(line)
        if posterior.gamma_draws is not None:
            gamma_mean = np.mean(posterior.gamma_draws, axis=0)
            print(f"{'':18} inclusion={np.array2string(gamma_mean, precision=3)}")


if __name__ == "__main__":
    main()
