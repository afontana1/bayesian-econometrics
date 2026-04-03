"""Synthetic regression data generation utilities."""

from __future__ import annotations

import numpy as np

from .models import RegressionData, RegressionGeneratorOptions


def _normal(rng: np.random.Generator, mean: float, variance: float, shape: tuple[int, ...]) -> np.ndarray:
    return mean + np.sqrt(variance) * rng.normal(size=shape)


def generate_regression_data(
    n: int,
    p: int,
    options: RegressionGeneratorOptions,
    rng: np.random.Generator | None = None,
) -> RegressionData:
    """Generate synthetic regression data using the MATLAB experiment settings.

    By default this preserves the original MATLAB behavior where the final
    coefficient vector is overwritten to a single active predictor.
    """
    rng = rng or np.random.default_rng()
    probs = rng.random(n)

    if options.distr == 0:
        disturbance = _normal(rng, 0.0, 1.0, (n,))
    elif options.distr == 1:
        disturbance = (
            (probs <= 1 / 5) * _normal(rng, -22 / 25, 1.0, (n,))
            + ((probs <= 2 / 5) & (probs > 1 / 5)) * _normal(rng, -49 / 125, (3 / 2) ** 2, (n,))
            + (probs > 2 / 5) * _normal(rng, 49 / 250, (5 / 9) ** 2, (n,))
        )
    elif options.distr == 2:
        disturbance = (probs > 1 / 3) * _normal(rng, 0.0, 1.0, (n,)) + (probs <= 1 / 3) * _normal(
            rng, 0.0, (1 / 10) ** 2, (n,)
        )
    elif options.distr == 3:
        disturbance = (probs <= 1 / 10) * _normal(rng, 0.0, 1.0, (n,)) + (probs > 1 / 10) * _normal(
            rng, 0.0, (1 / 10) ** 2, (n,)
        )
    elif options.distr == 4:
        disturbance = (probs <= 1 / 2) * _normal(rng, -3 / 2, (1 / 2) ** 2, (n,)) + (probs > 1 / 2) * _normal(
            rng, 3 / 2, (1 / 2) ** 2, (n,)
        )
    elif options.distr == 5:
        disturbance = (
            (probs <= 9 / 20) * _normal(rng, -6 / 5, (3 / 5) ** 2, (n,))
            + ((probs > 9 / 20) & (probs <= 18 / 20)) * _normal(rng, 6 / 5, (3 / 5) ** 2, (n,))
            + (probs > 18 / 20) * _normal(rng, 0.0, (1 / 4) ** 2, (n,))
        )
    else:
        raise ValueError("Wrong choice of options.distr")

    if options.corr == 0:
        x = rng.normal(size=(n, p))
    elif options.corr == 1:
        idx = np.arange(p)
        c = options.rho ** np.abs(np.subtract.outer(idx, idx))
        x = rng.normal(size=(n, p)) @ np.linalg.cholesky(c)
    elif options.corr == 2:
        temp = np.tril(rng.random((p, p)), -1)
        a = np.eye(p) + temp + temp.T
        c = a.T @ a
        scale = np.sqrt(np.diag(c))
        c = (c / scale[:, None]) / scale[None, :]
        x = rng.normal(size=(n, p)) @ np.linalg.cholesky(c)
    else:
        raise ValueError("Wrong choice of options.corr")

    if not options.sparse:
        beta = rng.uniform(-2.0, 2.0, size=p)
    else:
        beta = rng.uniform(-2.0, 2.0, size=p) * rng.binomial(1, options.q, size=p)

    if options.preserve_matlab_single_signal:
        beta = np.zeros(p)
        beta[0] = 1.0

    if options.hetero == 0:
        sigma2 = float(options.sigma)
    elif options.hetero == 1:
        sigma2 = rng.random() + (x**2) @ rng.random(p)
        sigma2 = sigma2 / (np.mean(sigma2) / options.sigma)
    else:
        raise ValueError("Wrong choice of options.hetero")

    y = x @ beta + np.sqrt(sigma2) * disturbance
    return RegressionData(y=y, x=x, beta_true=beta, sigma2_true=sigma2, disturbance=disturbance)
