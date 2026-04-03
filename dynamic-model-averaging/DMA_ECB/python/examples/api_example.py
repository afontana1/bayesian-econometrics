from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dma_ecb import DMAConfig, run_dma


def main() -> None:
    config = DMAConfig(
        h_fore=6,
        first_sample_ends="1990.Q4",
    )
    results = run_dma(config)

    payload = {
        "sample_size": len(results.yearlab),
        "num_models": len(results.model_index),
        "dma_mafe_sum": results.dma_stats.mafe_sum,
        "dma_msfe_root_sum": results.dma_stats.msfe_root_sum,
        "dma_bias_sum": results.dma_stats.bias_sum,
        "dms_mafe_sum": results.dms_stats.mafe_sum,
        "dms_msfe_root_sum": results.dms_stats.msfe_root_sum,
        "dms_bias_sum": results.dms_stats.bias_sum,
        "last_dma_forecast": float(results.y_t_dma[-1]),
        "last_best_model_forecast": float(results.y_t_best[-1]),
        "last_best_model_index": int(results.best_model[-1]),
        "last_model_probability": float(results.max_prob[-1]),
        "top_predictors_last_model": [
            results.xnames[index]
            for index in results.restricted_model_index[int(results.best_model[-1])]
        ],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
