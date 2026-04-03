"""Univariate stochastic-volatility random walk sampler.

This implements the seven-component Gaussian mixture approximation used in
the original MATLAB TVP code for sampling log-volatility states.
"""

from __future__ import annotations

import math

import numpy as np


MIXTURE_PI = np.array([0.0073, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.2575], dtype=float)
MIXTURE_MU = np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819], dtype=float) - 1.2704
MIXTURE_VAR = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261], dtype=float)


def _normpdf(x: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Minimal normal density helper to avoid extra dependencies."""
    z = (x - mean) / sigma
    return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * math.pi) * sigma)


def svrw(
    y_star: np.ndarray,
    h: np.ndarray,
    omega2h: float,
    vh: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample stochastic-volatility states from the random-walk model."""
    t = len(h)
    sigma = np.sqrt(MIXTURE_VAR)
    q = MIXTURE_PI * _normpdf(y_star[:, None], h[:, None] + MIXTURE_MU[None, :], sigma[None, :])
    q = np.clip(q, 1e-20, None)
    q = q / q.sum(axis=1, keepdims=True)
    cdf = np.cumsum(q, axis=1)
    draws = rng.random(t)[:, None]
    s = np.argmax(draws <= cdf, axis=1)

    # Random-walk precision matrix for the latent log-volatility path.
    h_diff = np.eye(t, dtype=float)
    for i in range(1, t):
        h_diff[i, i - 1] = -1.0
    inv_omega = np.diag(np.concatenate([[1.0 / vh], np.full(t - 1, 1.0 / omega2h)]))
    inv_sig = np.diag(1.0 / MIXTURE_VAR[s])
    d = MIXTURE_MU[s]
    kh = h_diff.T @ inv_omega @ h_diff + inv_sig
    chol = np.linalg.cholesky(kh)
    h_hat = np.linalg.solve(kh, inv_sig @ (y_star - d))
    h_new = h_hat + np.linalg.solve(chol.T, rng.standard_normal(t))
    return h_new, s
