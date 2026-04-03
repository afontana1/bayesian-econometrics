"""Modeler-oriented example for explicit prior and sampler configuration."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from tvpvar import (
    QPriorChoice,
    SamplerConfig,
    ShrinkagePriorConfig,
    ShrinkageTvpVarModel,
    TvpVarConfig,
    VPriorChoice,
)
from tvpvar.data import load_korobilis_shrinkage_dataset


def main() -> None:
    """Run the same estimator with explicit prior family choices."""

    dataset = load_korobilis_shrinkage_dataset(
        ROOT / "matlab" / "TVP_VAR_SHRINK" / "data" / "y2.dat",
        start_row=44,
    )

    model = ShrinkageTvpVarModel(
        model_config=TvpVarConfig(lags=2),
        sampler_config=SamplerConfig(n_draws=100, burn_in=50, thin=10, seed=321),
        prior_config=ShrinkagePriorConfig(
            vprior=VPriorChoice.INVERSE_GAMMA,
            qprior=QPriorChoice.SHRINKAGE_FULL_IW,
            phi1=10.0,
            phi2=1.0,
            kappa1=8.0,
            kappa2=0.01,
            rho1=8.0,
        ),
    )
    result = model.fit(dataset.values)
    print("Saved posterior draws:", result.draws.beta.shape[-1])


if __name__ == "__main__":
    main()
