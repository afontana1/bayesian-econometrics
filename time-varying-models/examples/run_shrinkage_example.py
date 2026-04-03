"""Analyst-oriented example for fitting the shrinkage TVP-VAR."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from tvpvar import SamplerConfig, ShrinkageTvpVarModel, TvpVarConfig
from tvpvar.data import load_korobilis_shrinkage_dataset, maybe_load_mat_labels


def main() -> None:
    """Fit the default shrinkage TVP-VAR on the archived MATLAB sample dataset."""

    data_path = ROOT / "matlab" / "TVP_VAR_SHRINK" / "data" / "y2.dat"
    labels_path = ROOT / "matlab" / "TVP_VAR_SHRINK" / "data" / "yearlab.mat"
    dataset = load_korobilis_shrinkage_dataset(data_path, start_row=44)
    labels = maybe_load_mat_labels(labels_path)

    model = ShrinkageTvpVarModel(
        model_config=TvpVarConfig(lags=2),
        sampler_config=SamplerConfig(n_draws=100, burn_in=50, thin=10, seed=123),
    )
    result = model.fit(dataset.values, labels=labels)
    print("Posterior beta mean shape:", result.posterior_beta_mean.shape)
    print("Posterior covariance mean shape:", result.posterior_covariance_mean.shape)
    irf = result.summarize_impulse_responses(horizon=12, shock_index=2, time_labels=[1975.0, 1981.75, 1996.0])
    print("Impulse response summary shape:", irf.quantiles.shape)


if __name__ == "__main__":
    main()
