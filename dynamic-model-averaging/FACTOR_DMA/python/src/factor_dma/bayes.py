"""Bayesian/state-space utilities shared by the benchmark models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky

from .stats import normal_pdf


SV_MIXTURE_WEIGHTS = np.array([0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750])
SV_MIXTURE_MEANS = np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819])
SV_MIXTURE_VARS = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261])


def mvnrnd(mu: np.ndarray, sigma: np.ndarray, cases: int = 1, rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw from a multivariate normal with a MATLAB-like fallback for near-singular covariance matrices."""

    rng = rng or np.random.default_rng()
    mu = np.asarray(mu, dtype=float).reshape(-1)
    sigma = np.asarray(sigma, dtype=float)
    jitter = 1e-10 * np.eye(sigma.shape[0])
    try:
        factor = cholesky(sigma, lower=False)
    except Exception:
        evals, evecs = np.linalg.eigh((sigma + sigma.T) / 2.0 + jitter)
        keep = evals > max(evals.max(), 1.0) * len(evals) * np.finfo(float).eps
        factor = np.diag(np.sqrt(evals[keep])) @ evecs[:, keep].T
    noise = rng.standard_normal((cases, factor.shape[0]))
    return noise @ factor + mu


def wishart(scale: np.ndarray, dof: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Wishart draw using the same Bartlett-style construction as the MATLAB helper."""

    rng = rng or np.random.default_rng()
    a = cholesky(scale, lower=False).T @ rng.standard_normal((scale.shape[0], dof))
    return a @ a.T


def carter_kohn(
    y: np.ndarray,
    z: np.ndarray,
    ht: np.ndarray,
    qt: np.ndarray,
    m: int,
    p: int,
    t: int,
    b0: np.ndarray,
    v0: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Carter-Kohn simulation smoother for the multivariate state-space case."""

    rng = rng or np.random.default_rng()
    bp = np.asarray(b0, dtype=float).reshape(-1, 1)
    vp = np.asarray(v0, dtype=float)
    bt = np.zeros((t, m))
    vt = np.zeros((m * m, t))
    log_lik = 0.0
    for i in range(t):
        r = ht[i * p : (i + 1) * p, :]
        h = z[i * p : (i + 1) * p, :]
        cfe = y[:, [i]] - h @ bp
        f = h @ vp @ h.T + r
        inv_f = np.linalg.inv(f)
        xxx = vp @ h.T @ inv_f
        btt = bp + xxx @ cfe
        vtt = vp - xxx @ h @ vp
        log_lik += np.linalg.slogdet(f)[1] + float(cfe.T @ inv_f @ cfe)
        if i < t - 1:
            bp = btt
            vp = vtt + qt
        bt[i, :] = btt.ravel()
        vt[:, i] = vtt.reshape(-1)
    bdraw = np.zeros((t, m))
    bdraw[-1, :] = mvnrnd(bt[-1, :], vt[:, -1].reshape(m, m), 1, rng=rng)[0]
    for i in range(t - 1):
        bf = bdraw[t - i - 1, :].reshape(-1, 1)
        btt = bt[t - i - 2, :].reshape(-1, 1)
        vtt = vt[:, t - i - 2].reshape(m, m)
        f = vtt + qt
        xxx = vtt @ np.linalg.inv(f)
        cfe = bf - btt
        bmean = btt + xxx @ cfe
        bvar = vtt - xxx @ vtt
        bdraw[t - i - 2, :] = mvnrnd(bmean.ravel(), bvar, 1, rng=rng)[0]
    return bdraw.T, float(log_lik)


def carter_kohn_univ(
    y: np.ndarray,
    z: np.ndarray,
    ht: np.ndarray,
    qt: np.ndarray,
    m: int,
    t: int,
    b0: np.ndarray,
    v0: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Carter-Kohn simulation smoother for the univariate observation case."""

    rng = rng or np.random.default_rng()
    bp = np.asarray(b0, dtype=float).reshape(-1, 1)
    vp = np.asarray(v0, dtype=float)
    bt = np.zeros((t, m))
    vt = np.zeros((m * m, t))
    log_lik = 0.0
    for i in range(t):
        h = z[[i], :]
        cfe = y[:, [i]] - h @ bp
        f = float(h @ vp @ h.T + ht[i])
        xxx = vp @ h.T / f
        btt = bp + xxx @ cfe
        vtt = vp - xxx @ h @ vp
        log_lik += math.log(f) + float(cfe.T @ cfe) / f
        if i < t - 1:
            bp = btt
            vp = vtt + np.diag(np.asarray(qt[i, :]).reshape(-1))
        bt[i, :] = btt.ravel()
        vt[:, i] = vtt.reshape(-1)
    bdraw = np.zeros((t, m))
    bdraw[-1, :] = mvnrnd(bt[-1, :], vt[:, -1].reshape(m, m), 1, rng=rng)[0]
    for i in range(t - 1):
        bf = bdraw[t - i - 1, :].reshape(-1, 1)
        btt = bt[t - i - 2, :].reshape(-1, 1)
        vtt = vt[:, t - i - 2].reshape(m, m)
        f = vtt + np.diag(np.asarray(qt[t - i - 2, :]).reshape(-1))
        xxx = vtt @ np.linalg.inv(f)
        cfe = bf - btt
        bmean = btt + xxx @ cfe
        bvar = vtt - xxx @ vtt
        bdraw[t - i - 2, :] = mvnrnd(bmean.ravel(), bvar, 1, rng=rng)[0]
    return bdraw.T, float(log_lik)


def sample_sv_mixture_indicators(residual_logs: np.ndarray, state_draw: np.ndarray, probs: np.ndarray | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample the stochastic-volatility mixture-state indicators."""

    rng = rng or np.random.default_rng()
    probs = SV_MIXTURE_WEIGHTS if probs is None else probs
    indicators = np.zeros(residual_logs.shape, dtype=int)
    for idx in np.ndindex(residual_logs.shape):
        weights = np.zeros_like(probs)
        for j in range(probs.size):
            mean = 2 * state_draw[idx] + SV_MIXTURE_MEANS[j] - 1.2704
            weights[j] = probs[j] * normal_pdf(float(residual_logs[idx]), mean, float(SV_MIXTURE_VARS[j]))
        weights /= np.sum(weights)
        indicators[idx] = rng.choice(np.arange(1, probs.size + 1), p=weights)
    return indicators
