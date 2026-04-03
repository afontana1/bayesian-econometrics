"""Run the standalone Skinny Gibbs workflow from the package API."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from linear_regression.skinny_gibbs import SkinnyGibbsConfig, generate_skinny_gibbs_demo_data, run_skinny_gibbs


def main() -> None:
    config = SkinnyGibbsConfig(
        sample_size=120,
        predictors=150,
        nsave=200,
        nburn=200,
        progress_every=100,
    )
    data_rng = np.random.default_rng(111)
    sampler_rng = np.random.default_rng(222)

    y, x, beta_true = generate_skinny_gibbs_demo_data(config=config, rng=data_rng)
    beta_draws, gamma_draws, sigma2_draws = run_skinny_gibbs(y=y, x=x, config=config, rng=sampler_rng)

    print("True nonzero coefficients:")
    print(np.flatnonzero(beta_true))
    print("\nPosterior mean inclusion probabilities for first 12 predictors:")
    print(np.mean(gamma_draws, axis=0)[:12])
    print("\nPosterior mean beta for first 12 predictors:")
    print(np.mean(beta_draws, axis=0)[:12])
    print("\nPosterior mean sigma^2:")
    print(float(np.mean(sigma2_draws)))


if __name__ == "__main__":
    main()
