from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from bqr import BayesianQuantileRegression, BQRConfig, load_dataset, prepare_regression_data


def main() -> None:
    dataset_path = REPO_ROOT / "matlab" / "data" / "ALL_DATA.xlsx"
    config = BQRConfig(
        nsave=8,
        nburn=8,
        lags=3,
        nfore=1,
        quantiles=(0.1, 0.5, 0.9),
        seed=2024,
    )

    dataset = load_dataset(dataset_path)
    regression_data = prepare_regression_data(dataset, config)
    result = BayesianQuantileRegression(config).fit(regression_data)

    print(f"response={result.response_name}")
    print(f"observations={regression_data.y.shape[0]}")
    print(f"predictors={regression_data.x.shape[1]}")
    print(f"quantiles={','.join(f'{q:.2f}' for q in result.quantiles)}")
    print(f"posterior_mean_shape={result.posterior_mean.shape}")
    print(f"last_sigma2={','.join(f'{value:.6f}' for value in result.sigma2_last)}")


if __name__ == "__main__":
    main()
