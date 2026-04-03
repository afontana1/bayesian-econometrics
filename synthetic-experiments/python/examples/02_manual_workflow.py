from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synthetic_experiments.config import DataGenerationConfig, PriorKind  # noqa: E402
from synthetic_experiments.data_generation import generate_regression  # noqa: E402
from synthetic_experiments.metrics import compute_metrics  # noqa: E402
from synthetic_experiments.sampler import BayesianRegressionSampler  # noqa: E402
from synthetic_experiments.selection import two_means_variable_selection  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(2026)
    data_config = DataGenerationConfig(
        corr=1,
        rho=0.3,
        hetero=True,
        sigma=2.0,
        r2=0.5,
    )

    sample = generate_regression(n=100, p=40, config=data_config, rng=rng)

    sampler = BayesianRegressionSampler()
    posterior = sampler.sample(
        y=sample.y,
        x=sample.x,
        nsave=300,
        nburn=100,
        prior=PriorKind.HORSESHOE_MIXTURE,
        conjugate=True,
        rng=np.random.default_rng(7),
    )

    selected_beta = two_means_variable_selection(posterior.beta_draws.T)
    metrics = compute_metrics(
        x=sample.x,
        beta_draws=posterior.beta_draws,
        sigma2_draws=posterior.sigma2_draws,
        beta_true=sample.beta_true,
        selected_beta=selected_beta,
    )

    print("Generated dataset:")
    print(f"  y shape: {sample.y.shape}")
    print(f"  x shape: {sample.x.shape}")
    print(f"  true signal count: {np.count_nonzero(sample.beta_true)}")
    print()
    print("Posterior output:")
    print(f"  beta_draws shape: {posterior.beta_draws.shape}")
    print(f"  sigma2_draws shape: {posterior.sigma2_draws.shape}")
    print(f"  selected signal count: {np.count_nonzero(selected_beta)}")
    print()
    print("Metrics:")
    print(metrics)


if __name__ == "__main__":
    main()
