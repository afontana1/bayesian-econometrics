from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from synthetic_experiments.config import DataGenerationConfig


@dataclass(frozen=True)
class RegressionSample:
    y: np.ndarray
    x: np.ndarray
    beta_true: np.ndarray
    sigma2_true: float | np.ndarray


def generate_regression(
    n: int,
    p: int,
    config: DataGenerationConfig,
    rng: np.random.Generator,
) -> RegressionSample:
    if config.corr == 0:
        x = rng.normal(size=(n, p))
    elif config.corr == 1:
        powers = np.arange(p)
        correlation = config.rho ** np.abs(np.subtract.outer(powers, powers))
        x = rng.normal(size=(n, p)) @ np.linalg.cholesky(correlation)
    else:
        raise ValueError("Unsupported corr setting. Expected 0 or 1.")

    x = _zscore_columns(x)

    beta_true = np.zeros(p)
    beta_true[:6] = np.array([1.5, -1.5, 2.0, -2.0, 2.5, -2.5])

    sigma2 = config.sigma**2
    scale = np.sqrt((sigma2 / np.dot(beta_true, beta_true)) * (config.r2 / (1.0 - config.r2)))
    beta_true = scale * beta_true

    if config.hetero:
        variance = rng.random() + (x**2) @ rng.random(p)
        variance = variance / (variance.mean() / config.sigma)
        sigma2_true = variance
    else:
        sigma2_true = config.sigma

    y = x @ beta_true + np.sqrt(sigma2_true) * rng.normal(size=n)
    return RegressionSample(y=y, x=x, beta_true=beta_true, sigma2_true=sigma2_true)


def _zscore_columns(x: np.ndarray) -> np.ndarray:
    means = x.mean(axis=0)
    stds = x.std(axis=0, ddof=0)
    stds = np.where(stds == 0.0, 1.0, stds)
    return (x - means) / stds
