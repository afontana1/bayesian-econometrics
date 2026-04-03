"""CLI entry point for the Skinny Gibbs demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from linear_regression.skinny_gibbs import SkinnyGibbsConfig, generate_skinny_gibbs_demo_data, run_skinny_gibbs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skinny Gibbs demo for variable selection.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--predictors", type=int, default=2000)
    parser.add_argument("--nsave", type=int, default=2000)
    parser.add_argument("--nburn", type=int, default=2000)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    """Run the demo and print true vs posterior-mean coefficients."""
    args = parse_args()
    config = SkinnyGibbsConfig(
        sample_size=args.sample_size,
        predictors=args.predictors,
        nsave=args.nsave,
        nburn=args.nburn,
        progress_every=args.progress_every,
    )
    rng = np.random.default_rng(args.seed)
    y, x, beta_true = generate_skinny_gibbs_demo_data(config=config, rng=rng)
    beta_draws, _, _ = run_skinny_gibbs(y=y, x=x, config=config, rng=np.random.default_rng(args.seed + 1))

    print("TRUE VALUE OF BETA       POSTERIOR MEAN OF BETA")
    print(np.column_stack([beta_true, np.mean(beta_draws, axis=0)]))


if __name__ == "__main__":
    main()
