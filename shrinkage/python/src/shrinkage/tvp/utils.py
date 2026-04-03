"""TVP helper functions consolidated from the MATLAB folders."""

from __future__ import annotations

import numpy as np

from ..core.random import draw_gamma


def sur_form(x: np.ndarray) -> np.ndarray:
    """Build the stacked SUR-style design matrix used in TVP samplers."""
    t, p = x.shape
    out = np.zeros((t, t * p), dtype=float)
    for i in range(t):
        out[i, i * p : (i + 1) * p] = x[i]
    return out


def difference_operator(t: int, p: int) -> np.ndarray:
    """Construct the state-difference operator for TVP coefficient paths."""
    tp = t * p
    h = np.eye(tp, dtype=float)
    for row in range(p, tp):
        h[row, row - p] = -1.0
    return h


def randn_gibbs(y: np.ndarray, x: np.ndarray, mean: np.ndarray, lam: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Gaussian draw used by the KR-style Gibbs samplers."""
    u = rng.normal(loc=mean, scale=np.sqrt(lam))
    v = x @ u + rng.standard_normal(n)
    weighted = lam[:, None] * x.T
    v_star = np.linalg.solve((x @ weighted) + np.eye(n), y - v)
    return u + weighted @ v_star


def student_t_prior(beta: np.ndarray, b0: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update local shrinkage variances under the Student-t hierarchy."""
    s1 = 1.5
    s2 = b0 + (beta * beta) / 2.0
    inv_q = np.array([draw_gamma(s1, rate, rng) for rate in s2], dtype=float)
    q = 1.0 / inv_q
    mean = np.zeros(len(beta), dtype=float)
    return q, inv_q, mean


def horseshoe_prior(
    beta: np.ndarray,
    n: int,
    tau_sq: float,
    xi: float,
    nu: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Update shrinkage terms under a horseshoe prior hierarchy."""
    rate = (beta * beta) / (2.0 * tau_sq) + 1.0 / nu
    lambda_sq = np.minimum(1e6, np.array([1.0 / draw_gamma(1.0, r, rng) for r in rate], dtype=float))
    nu = np.array([1.0 / draw_gamma(1.0, 1.0 + 1.0 / lsq, rng) for lsq in lambda_sq], dtype=float)
    rate_tau = 1.0 / xi + np.sum((beta * beta) / (2.0 * lambda_sq))
    tau_sq = min(1e6, 1.0 / draw_gamma((n + 1) / 2.0, rate_tau, rng))
    xi = 1.0 / draw_gamma(1.0, 1.0 + 1.0 / tau_sq, rng)
    q = lambda_sq * tau_sq
    inv_q = 1.0 / q
    mean = np.zeros(len(beta), dtype=float)
    return q, inv_q, mean, lambda_sq, tau_sq, xi, nu
