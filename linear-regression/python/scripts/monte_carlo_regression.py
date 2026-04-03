"""CLI entry point for the Monte Carlo prior comparison experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from linear_regression import BayesianRegressionSampler, MCMCConfig, PriorKind, RegressionGeneratorOptions, generate_regression_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monte Carlo comparison of Bayesian regression priors.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--p", type=int, default=5)
    parser.add_argument("--nsave", type=int, default=2000)
    parser.add_argument("--nburn", type=int, default=1000)
    parser.add_argument("--progress-every", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    """Run the regression comparison and print compact summary tables."""
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    options = RegressionGeneratorOptions(
        sparse=True,
        q=0.1,
        corr=0,
        distr=0,
        hetero=0,
        sigma=0.1,
        preserve_matlab_single_signal=True,
    )
    data = generate_regression_data(n=args.n, p=args.p, options=options, rng=rng)

    config = MCMCConfig(nsave=args.nsave, nburn=args.nburn, progress_every=args.progress_every)
    results = {}
    for prior_kind in PriorKind:
        sampler = BayesianRegressionSampler(prior_kind=prior_kind, config=config, rng=np.random.default_rng(args.seed + int(prior_kind)))
        results[prior_kind] = sampler.sample(data.y, data.x)

    beta_columns = [data.beta_true]
    for prior_kind in PriorKind:
        beta_columns.append(np.mean(results[prior_kind].beta_draws, axis=0))
    print(np.column_stack(beta_columns))

    sigma_columns = [np.atleast_1d(np.mean(np.atleast_1d(data.sigma2_true)))]
    for prior_kind in PriorKind:
        sigma_columns.append(np.atleast_1d(np.mean(results[prior_kind].sigma2_draws)))
    print(np.column_stack(sigma_columns))

    gamma_columns = [(data.beta_true != 0).astype(float)]
    for prior_kind in PriorKind:
        posterior = results[prior_kind]
        if posterior.gamma_draws is None:
            gamma_columns.append(np.full(args.p, np.nan))
        else:
            gamma_columns.append(np.mean(posterior.gamma_draws, axis=0))
    print(np.column_stack(gamma_columns))


if __name__ == "__main__":
    main()
