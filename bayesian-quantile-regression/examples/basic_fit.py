from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from bqr import BayesianQuantileRegression, BQRConfig, load_dataset, prepare_regression_data


def main() -> None:
    dataset_path = REPO_ROOT / "matlab" / "data" / "ALL_DATA.xlsx"
    config = BQRConfig(
        nsave=10,
        nburn=10,
        lags=2,
        nfore=1,
        seed=1234,
    )

    dataset = load_dataset(dataset_path)
    regression_data = prepare_regression_data(dataset, config)
    result = BayesianQuantileRegression(config).fit(regression_data)

    posterior_mean = result.posterior_mean
    median_idx = int(np.argmin(np.abs(result.quantiles - 0.50)))

    print(f"quantiles={','.join(f'{q:.2f}' for q in result.quantiles)}")
    print(f"beta_draws_shape={result.beta_draws.shape}")
    print("median_quantile_coefficients:")
    for name, value in zip(result.feature_names, posterior_mean[:, median_idx], strict=True):
        print(f"  {name}: {value:.6f}")


if __name__ == "__main__":
    main()
