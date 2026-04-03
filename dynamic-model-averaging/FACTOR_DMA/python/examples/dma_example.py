from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import numpy as np
    from factor_dma.dma import root_dma_config, run_dma
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This example requires the FACTOR_DMA runtime dependencies. "
        "Install them with `pip install -e .` or `pip install -r requirements.txt`."
    ) from exc


def main() -> None:
    config = root_dma_config(horizon=12)
    results = run_dma(config)

    payload = {
        "sample_size": len(results.yearlab),
        "num_models": len(results.model_indices),
        "msfe_sum": float(np.sum(results.summary.msfe)),
        "mafe_sum": float(np.sum(results.summary.mafe)),
        "log_pl_sum": float(np.sum(results.summary.log_predictive_likelihood)),
        "last_dma_forecast": float(results.y_dma[-1]),
        "last_actual": float(results.y_actual[-1]),
        "last_best_model": int(results.best_model[-1]),
        "last_best_model_probability": float(results.max_prob[-1]),
        "factor_inclusion_last_period": {
            name: float(probability)
            for name, probability in zip(results.predictor_names[2:10], results.pfact[-1])
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
