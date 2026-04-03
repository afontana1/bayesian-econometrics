from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from synthetic_experiments.config import PriorKind
from synthetic_experiments.priors import ContinuousPriorState, ContinuousPriorUpdater, PriorFactory


@dataclass(frozen=True)
class SamplerResult:
    beta_draws: np.ndarray
    sigma2_draws: np.ndarray


class BayesianRegressionSampler:
    def __init__(self, prior_updater: ContinuousPriorUpdater | None = None) -> None:
        self._prior_updater = prior_updater or ContinuousPriorUpdater()

    def sample(
        self,
        y: np.ndarray,
        x: np.ndarray,
        nsave: int,
        nburn: int,
        prior: PriorKind,
        conjugate: bool,
        rng: np.random.Generator,
    ) -> SamplerResult:
        n, p = x.shape
        state = PriorFactory.create(prior, p)
        beta = rng.normal(size=p)

        beta_draws = np.zeros((nsave, p))
        sigma2_draws = np.zeros(nsave)
        c = 0.1
        d = 0.1

        for irep in range(nsave + nburn):
            qinv = 1.0 / np.maximum(state.q, 1e-12)
            residual = y - x @ beta
            sse = float(residual @ residual)

            if conjugate:
                shape = c + 0.5 * n + 0.5 * p
                rate = d + 0.5 * sse + 0.5 * beta @ (qinv * beta)
            else:
                shape = c + 0.5 * n
                rate = d + 0.5 * sse

            sigma2 = 1.0 / rng.gamma(shape=shape, scale=1.0 / rate)
            beta = draw_beta(y=y, x=x, q=state.q, sigma2=sigma2, conjugate=conjugate, rng=rng)
            state = self._prior_updater.update(state=state, beta=beta, sigma2=sigma2, conjugate=conjugate, rng=rng)

            if irep >= nburn:
                draw_index = irep - nburn
                beta_draws[draw_index, :] = beta
                sigma2_draws[draw_index] = sigma2

        return SamplerResult(beta_draws=beta_draws, sigma2_draws=sigma2_draws)


def draw_beta(
    y: np.ndarray,
    x: np.ndarray,
    q: np.ndarray,
    sigma2: float,
    conjugate: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    n, p = x.shape

    if conjugate:
        if p < n:
            xx = x.T @ x
            qinv = np.diag(1.0 / np.maximum(q, 1e-12))
            l = np.linalg.cholesky(xx + qinv)
            v = np.linalg.solve(l, x.T @ y)
            mu = np.linalg.solve(l.T, v)
            u = np.linalg.solve(l.T, rng.normal(size=p))
            return mu + np.sqrt(sigma2) * u

        phi = x / np.sqrt(sigma2)
        alpha = y / np.sqrt(sigma2)
        d = sigma2 * q
    else:
        if p < n:
            xx = x.T @ x
            qinv = np.diag(1.0 / np.maximum(q, 1e-12))
            l = np.linalg.cholesky(xx / sigma2 + qinv)
            v = np.linalg.solve(l, x.T @ y)
            mu = np.linalg.solve(l.T, v)
            u = np.linalg.solve(l.T, rng.normal(size=p))
            return mu / sigma2 + u

        phi = x / np.sqrt(sigma2)
        alpha = y / np.sqrt(sigma2)
        d = q

    dphi = d[:, None] * phi.T
    u = rng.normal(scale=np.sqrt(d), size=p)
    v = phi @ u + rng.normal(size=n)
    w_star = np.linalg.solve(phi @ dphi + np.eye(n), alpha - v)
    return u + dphi @ w_star
