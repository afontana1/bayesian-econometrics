from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from bqr import BQRConfig, load_dataset, prepare_regression_data


def main() -> None:
    dataset_path = REPO_ROOT / "matlab" / "data" / "ALL_DATA.xlsx"
    dataset = load_dataset(dataset_path)
    regression_data = prepare_regression_data(dataset, BQRConfig(lags=2, nfore=1))

    print(f"data_source={dataset.source_path}")
    print(f"raw_values_shape={dataset.values.shape}")
    print(f"transformed_values_shape={regression_data.transformed_data.shape}")
    print(f"design_matrix_shape={regression_data.x.shape}")
    print(f"response_shape={regression_data.y.shape}")
    print(f"response_name={regression_data.response_name}")
    print(f"first_response_date={regression_data.response_dates[0]}")
    print("first_five_features=" + ",".join(regression_data.feature_names[:5]))


if __name__ == "__main__":
    main()
