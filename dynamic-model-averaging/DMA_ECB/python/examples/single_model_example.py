from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dma_ecb import SingleModelConfig, run_single_model


def main() -> None:
    config = SingleModelConfig(
        h_fore=6,
        lambda_=0.95,
        kappa=0.95,
    )
    results = run_single_model(config)

    payload = {
        "sample_size": len(results.yearlab),
        "num_regressors": len(results.xnames),
        "last_prediction": float(results.y_t_pred[-1]),
        "last_observation": float(results.y_t[-1]),
        "last_forecast_error": float(results.e_t[-1]),
        "last_variance": float(results.v_t[-1]),
        "last_coefficients": results.theta_update[:, -1].tolist(),
        "predictor_names": results.xnames,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
