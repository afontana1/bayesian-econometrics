from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python" / "src"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from dynamic_bayesian_learning import ModelConfig, run_pipeline


def main() -> None:
    data_dir = REPO_ROOT / "matlab" / "bkks-files" / "CODE" / "Data_Store"
    config = ModelConfig(data_dir=data_dir)
    results = run_pipeline(config)

    print("Dynamic Bayesian Learning pipeline")
    print(f"Data directory: {data_dir}")
    print(f"Models evaluated: {results.model_index.shape[0]}")
    print(f"Forecast array shape: {results.filter_results.y_pred.shape}")
    print(
        "Average predictive log likelihood: "
        f"{results.evaluation_results.average_predictive_log_likelihood:.6f}"
    )


if __name__ == "__main__":
    main()
