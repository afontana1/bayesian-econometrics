"""Command-line entry point for the Python port."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .benchmarks import run_competing_forecasts, run_ols_recursive, run_structural_breaks, run_tvp_ar, run_uc_sv
from .dma import dma11_config, root_dma_config, run_dma, train_dma_config


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def main() -> None:
    """Parse CLI arguments and dispatch to a model runner."""

    parser = argparse.ArgumentParser(prog="factor-dma")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dma_parser = subparsers.add_parser("dma")
    dma_parser.add_argument("--variant", choices=["root", "11", "train"], default="root")
    dma_parser.add_argument("--horizon", type=int, default=None)

    competing_parser = subparsers.add_parser("competing")
    competing_parser.add_argument("--target", choices=["iop", "cpi"], default="iop")
    competing_parser.add_argument("--horizon", type=int, default=1)

    ols_parser = subparsers.add_parser("ols-ar")
    ols_parser.add_argument("--target", choices=["iop", "cpi"], default="iop")
    ols_parser.add_argument("--horizon", type=int, default=1)
    ols_parser.add_argument("--lags", type=int, default=2)

    tvp_parser = subparsers.add_parser("tvp-ar")
    tvp_parser.add_argument("--target", choices=["iop", "cpi"], default="cpi")
    tvp_parser.add_argument("--horizon", type=int, default=12)

    ucsv_parser = subparsers.add_parser("uc-sv")
    ucsv_parser.add_argument("--target", choices=["iop", "cpi"], default="cpi")
    ucsv_parser.add_argument("--horizon", type=int, default=12)

    sb_parser = subparsers.add_parser("structural-breaks")
    sb_parser.add_argument("--target", choices=["iop", "cpi"], default="cpi")
    sb_parser.add_argument("--horizon", type=int, default=12)

    args = parser.parse_args()

    if args.command == "dma":
        if args.variant == "root":
            config = root_dma_config(args.horizon or 12)
        elif args.variant == "11":
            config = dma11_config(args.horizon or 1)
        else:
            config = train_dma_config(args.horizon or 1)
        result = run_dma(config)
        payload = {
            "summary": {
                "msfe_sum": float(np.sum(result.summary.msfe)),
                "mafe_sum": float(np.sum(result.summary.mafe)),
                "log_pl_sum": float(np.sum(result.summary.log_predictive_likelihood)),
            },
            "best_model": result.best_model,
            "max_prob": result.max_prob,
            "expected_size": result.expected_size,
        }
    elif args.command == "competing":
        payload = run_competing_forecasts(target=args.target, horizon=args.horizon)
    elif args.command == "ols-ar":
        result = run_ols_recursive(target=args.target, horizon=args.horizon, lags=args.lags)
        payload = {
            "median_forecast": result.median_forecast,
            "actual": result.actual,
            "summary": result.summary.log_predictive_likelihood,
        }
    elif args.command == "tvp-ar":
        result = run_tvp_ar(target=args.target, horizon=args.horizon)
        payload = {
            "median_forecast": result.median_forecast,
            "actual": result.actual,
            "summary": result.summary.log_predictive_likelihood,
        }
    elif args.command == "uc-sv":
        result = run_uc_sv(target=args.target, horizon=args.horizon)
        payload = {
            "median_forecast": result.median_forecast,
            "actual": result.actual,
            "summary": result.summary.log_predictive_likelihood,
        }
    else:
        result = run_structural_breaks(target=args.target, horizon=args.horizon)
        payload = {
            "median_forecast": result.median_forecast,
            "actual": result.actual,
            "summary": result.summary.log_predictive_likelihood,
        }

    print(json.dumps(payload, default=_json_default, indent=2))


if __name__ == "__main__":
    main()
