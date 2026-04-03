"""Analyst-oriented example using the high-level SSVS VAR interface."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from ssvs_var import BayesianSSVSVAR, RegressionPriorConfig, SamplerConfig, VARSimulationSpec, simulate_var


def main() -> None:
    """Run a compact analyst workflow with posterior summaries."""

    phi = np.array(
        [
            [1.0, 1.0],
            [0.7, 0.0],
            [0.0, 0.7],
        ]
    )
    psi = np.array([[1.0, 0.3], [0.0, 1.0]])
    data = simulate_var(
        VARSimulationSpec(
            n_obs=250,
            n_series=2,
            lags=1,
            phi=phi,
            psi=psi,
            include_constant=True,
        ),
        random_seed=123,
    )

    model = BayesianSSVSVAR(
        lags=1,
        include_constant=True,
        regression_prior=RegressionPriorConfig(unrestricted_regressor_indices=(0,)),
        sampler_config=SamplerConfig(nsave=200, nburn=200, thin=2, random_seed=42, progress_interval=100),
    )
    result = model.fit(data, verbose=True)

    print("Posterior mean coefficients:")
    print(result.posterior_mean_coefficients)
    print()
    print("Posterior inclusion probabilities:")
    print(result.gamma_probabilities)


if __name__ == "__main__":
    main()
