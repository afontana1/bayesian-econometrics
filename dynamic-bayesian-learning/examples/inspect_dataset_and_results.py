from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python" / "src"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from dynamic_bayesian_learning import HyperparameterGrid, ModelConfig, run_pipeline
from dynamic_bayesian_learning.data import load_dataset


def main() -> None:
    data_dir = REPO_ROOT / "matlab" / "bkks-files" / "CODE" / "Data_Store"
    dataset = load_dataset(data_dir)

    print("Loaded dataset")
    print(f"y shape: {dataset.y.shape}")
    print(f"asset predictor shape: {dataset.asset_predictors.shape}")
    print(f"global predictor shape: {dataset.global_predictors.shape}")
    print(f"country count: {dataset.country_count}")

    config = ModelConfig(
        data_dir=data_dir,
        hyperparameters=HyperparameterGrid(
            intercept_variance=(0.0,),
            own_lag_variance=(0.1,),
            cross_lag_variance=(0.1,),
            uip_variance=(0.0,),
            int_diff_variance=(0.0,),
            stock_growth_variance=(0.0,),
            oil_variance=(0.0,),
            delta=(0.97,),
            lambda_=(1.0,),
            reserve=(0.0,),
        ),
    )
    results = run_pipeline(config)

    first_model_forecast = results.filter_results.y_pred[:, :, 0]
    first_country_error = results.filter_results.errors[0, :, 0]
    rmse = float(np.sqrt(np.nanmean(first_country_error**2)))

    print("\nInspecting outputs")
    print(f"First model forecast shape: {first_model_forecast.shape}")
    print(f"First-country RMSE for model 0: {rmse:.6f}")
    print(
        "Tracked regressor inclusion totals: "
        f"{results.evaluation_results.total_inclusion_counts}"
    )


if __name__ == "__main__":
    main()
