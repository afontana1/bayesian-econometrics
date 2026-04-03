from __future__ import annotations

import argparse
import json

from .config import DMAConfig, SingleModelConfig
from .dma import run_dma
from .single_model import run_single_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic Model Averaging ECB port")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("dma", help="Run the full dynamic model averaging workflow")
    subparsers.add_parser("single", help="Run the single-model TVP demonstration")
    args = parser.parse_args()

    if args.command == "dma":
        results = run_dma(DMAConfig())
        payload = {
            "t": len(results.yearlab),
            "k": results.prob_update.shape[1],
            "dma_stats": results.dma_stats.__dict__,
            "dms_stats": results.dms_stats.__dict__,
            "best_model_last": int(results.best_model[-1]),
            "max_prob_last": float(results.max_prob[-1]),
        }
    else:
        results = run_single_model(SingleModelConfig())
        payload = {
            "t": len(results.yearlab),
            "num_regressors": results.theta_pred.shape[0],
            "last_prediction": float(results.y_t_pred[-1]),
            "last_variance": float(results.v_t[-1]),
        }

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
