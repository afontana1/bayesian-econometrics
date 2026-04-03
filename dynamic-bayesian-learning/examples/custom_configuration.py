from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python" / "src"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from dynamic_bayesian_learning import HyperparameterGrid, ModelConfig, run_pipeline


def main() -> None:
    data_dir = REPO_ROOT / "matlab" / "bkks-files" / "CODE" / "Data_Store"
    hyperparameters = HyperparameterGrid(
        intercept_variance=(0.0, 10.0),
        own_lag_variance=(0.1, 0.5),
        cross_lag_variance=(0.1,),
        uip_variance=(0.0, 1.0),
        int_diff_variance=(0.0,),
        stock_growth_variance=(0.0, 1.0),
        oil_variance=(0.0, 1.0),
        delta=(0.97,),
        lambda_=(1.0,),
        reserve=(0.0,),
    )
    config = ModelConfig(
        data_dir=data_dir,
        lags=4,
        burn_in=80,
        state_covariance_scale=1.0,
        hyperparameters=hyperparameters,
    )
    results = run_pipeline(config)

    last_selected = results.evaluation_results.selected_hyperparameters[-1]
    print("Custom configuration run")
    print(f"Models evaluated: {results.model_index.shape[0]}")
    print(f"Selected alpha values: {config.alpha_grid}")
    print(
        "Average predictive log likelihood: "
        f"{results.evaluation_results.average_predictive_log_likelihood:.6f}"
    )
    print(f"Last selected hyperparameter row: {last_selected}")


if __name__ == "__main__":
    main()
