"""Modeler-oriented example showing custom prior configuration."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from ssvs_var import BayesianSSVSVAR, RegressionPriorConfig, SamplerConfig, SSVSPriorConfig
from ssvs_var.simulation import george_sun_ni_example_data


def main() -> None:
    """Fit the default George-Sun-Ni synthetic example with custom priors."""

    data = george_sun_ni_example_data(random_seed=123)
    model = BayesianSSVSVAR(
        lags=1,
        include_constant=True,
        regression_prior=RegressionPriorConfig(
            unrestricted_regressor_indices=(0,),
            unrestricted_mean=1.0,
            unrestricted_variance=0.1,
        ),
        ssvs_prior=SSVSPriorConfig(
            tau0=0.1,
            tau1=9.0,
            kappa0=0.1,
            kappa1=6.0,
            p_inclusion=0.5,
            q_inclusion=0.7,
        ),
        sampler_config=SamplerConfig(nsave=150, nburn=150, thin=1, random_seed=7, progress_interval=50),
    )
    result = model.fit(data, verbose=True)

    print("Posterior mean PSI matrix:")
    print(result.posterior_mean_psi)


if __name__ == "__main__":
    main()
