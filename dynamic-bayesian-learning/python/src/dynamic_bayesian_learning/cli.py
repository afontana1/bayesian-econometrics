"""Command-line entry point for running the Python port."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ModelConfig
from .pipeline import run_pipeline


def main() -> None:
    """Parse CLI arguments, run the pipeline, and print a compact summary."""
    parser = argparse.ArgumentParser(description="Run the Dynamic Bayesian Learning Python port.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ModelConfig.data_dir,
        help="Directory containing the MATLAB .mat data files.",
    )
    parser.add_argument("--lags", type=int, default=ModelConfig.lags, help="Number of VAR lags.")
    parser.add_argument("--burn-in", type=int, default=ModelConfig.burn_in, help="Burn-in period used for evaluation.")
    parser.add_argument(
        "--state-covariance-scale",
        type=float,
        default=ModelConfig.state_covariance_scale,
        help="Initial scaling factor for the state covariance matrix.",
    )
    args = parser.parse_args()

    config = ModelConfig(
        data_dir=args.data_dir,
        lags=args.lags,
        burn_in=args.burn_in,
        state_covariance_scale=args.state_covariance_scale,
    )
    results = run_pipeline(config, base_dir=Path(__file__).resolve().parents[2])
    print(f"Models evaluated: {results.model_index.shape[0]}")
    print(f"Average predictive log likelihood: {results.evaluation_results.average_predictive_log_likelihood:.6f}")


if __name__ == "__main__":
    main()
