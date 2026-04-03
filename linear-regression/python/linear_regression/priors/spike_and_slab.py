"""Spike-and-slab and stochastic-search prior implementations."""

from __future__ import annotations

import numpy as np

from ..math_utils import log_normal_pdf, normal_pdf, safe_clip_probabilities, student_t_pdf
from ..models import PriorKind, PriorState
from ..samplers import bernoulli_mv_sample, sample_inverse_gaussian
from .base import PriorStrategy


class SpikeAndSlabPriorStrategy(PriorStrategy):
    """Prior strategy for SSVS-style models with inclusion indicators."""

    @property
    def uses_model_indicators(self) -> bool:
        return True

    def initialize(self, p: int, n: int) -> PriorState:
        tau1 = np.ones(p)
        tau0 = (1.0 / n) * np.ones(p)
        pi0 = 0.2

        if self.prior_kind == PriorKind.SSVS_NORMAL:
            fvalue = student_t_pdf(np.sqrt(2.1 * np.log(p + 1)), 5.0)
            tau1 = np.maximum(100.0 * tau0, pi0 * tau0 / ((1.0 - pi0) * fvalue))
            return PriorState(q=tau1.copy(), gamma=np.ones(p, dtype=int), tau0=tau0, tau1=tau1, pi0=pi0)
        if self.prior_kind == PriorKind.SSVS_STUDENT:
            return PriorState(q=tau1.copy(), gamma=np.ones(p, dtype=int), tau0=tau0, tau1=tau1, pi0=pi0, kappa=0.01)
        if self.prior_kind == PriorKind.SSVS_LASSO:
            return PriorState(q=tau1.copy(), gamma=np.ones(p, dtype=int), tau0=tau0, tau1=tau1, pi0=pi0, kappa=3.0)
        if self.prior_kind == PriorKind.SNS_LASSO:
            return PriorState(q=tau1.copy(), gamma=np.ones(p, dtype=int), tau0=tau0, tau1=tau1, pi0=pi0, kappa=3.0)
        if self.prior_kind == PriorKind.SSVS_HORSESHOE:
            return PriorState(
                q=tau1.copy(),
                gamma=np.ones(p, dtype=int),
                tau0=tau0,
                tau1=tau1,
                pi0=pi0,
                kappa=1.0,
                xi=1.0,
                nu=np.ones(p),
            )
        raise ValueError(f"Unsupported SSVS prior: {self.prior_kind}")

    def update(
        self,
        *,
        y: np.ndarray,
        x: np.ndarray,
        beta: np.ndarray,
        sigma2: float,
        state: PriorState,
        rng: np.random.Generator,
    ) -> PriorState:
        del y, x
        gamma = np.asarray(state.gamma, dtype=int)
        tau0 = np.asarray(state.tau0, dtype=float)
        tau1 = np.asarray(state.tau1, dtype=float)
        pi0 = float(state.pi0)

        l0 = (1.0 - pi0) * normal_pdf(beta, 0.0, np.sqrt(tau0))
        l1 = pi0 * normal_pdf(beta, 0.0, np.sqrt(tau1))
        odds = np.minimum(l1 / np.maximum(l0, 1e-12), 1e7)
        gamma = bernoulli_mv_sample(rng, odds / (1.0 + odds))
        pi0 = rng.beta(1.0 + np.sum(gamma == 1), 1.0 + np.sum(gamma == 0))

        if self.prior_kind == PriorKind.SSVS_NORMAL:
            pass
        elif self.prior_kind == PriorKind.SSVS_STUDENT:
            rho1 = 1.5
            rho2 = float(state.kappa) + (beta**2) / 2.0
            tau1 = 1.0 / rng.gamma(shape=rho1, scale=1.0 / rho2)
            tau0 = tau1 * 1e-3
        elif self.prior_kind == PriorKind.SSVS_LASSO:
            lam1 = rng.gamma(shape=np.sum(gamma) + 1.0, scale=0.5 * np.sum(tau1 * gamma) + float(state.kappa))
            means = np.sqrt(np.divide(lam1 * sigma2, np.maximum(beta**2, 1e-12)))
            tau1 = np.minimum(1.0 / sample_inverse_gaussian(rng, means, lam1), 1e6)
            tau0 = tau1 * 1e-3
        elif self.prior_kind == PriorKind.SNS_LASSO:
            lam0 = rng.gamma(shape=np.sum(1 - gamma) + 1.0, scale=0.5 * np.sum(tau0 * (1 - gamma)) + float(state.kappa))
            lam1 = 0.1
            mean0 = np.sqrt(np.divide(lam0 * sigma2, np.maximum(beta**2, 1e-12)))
            mean1 = np.sqrt(np.divide(lam1 * sigma2, np.maximum(beta**2, 1e-12)))
            tau0 = np.minimum(1.0 / sample_inverse_gaussian(rng, mean0, lam0), 1e6)
            tau1 = np.minimum(1.0 / sample_inverse_gaussian(rng, mean1, lam1), 1e6)
        elif self.prior_kind == PriorKind.SSVS_HORSESHOE:
            kappa = float(state.kappa)
            xi = float(state.xi)
            nu = np.asarray(state.nu, dtype=float)

            rate = 1.0 / np.maximum(nu, 1e-12) + (beta**2) / max(2.0 * kappa * sigma2, 1e-12)
            lambda_local = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

            rate = 1.0 / max(xi, 1e-12) + (0.5 / sigma2) * np.sum((beta**2 / np.maximum(lambda_local, 1e-12)) * gamma)
            kappa = 1.0 / rng.gamma(shape=(np.sum(gamma) + 1.0) / 2.0, scale=1.0 / rate)

            rate = 1.0 + 1.0 / np.maximum(lambda_local, 1e-12)
            nu = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

            rate = 1.0 + 1.0 / max(kappa, 1e-12)
            xi = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

            tau1 = lambda_local * kappa
            tau0 = np.full_like(tau1, 1e-3)
            state.kappa = kappa
            state.xi = xi
            state.nu = nu
            state.lambda_local = lambda_local

        state.gamma = gamma
        state.pi0 = pi0
        state.tau0 = tau0
        state.tau1 = tau1
        state.q = (1 - gamma) * tau0 + gamma * tau1
        return state


class StochasticSearchPriorStrategy(PriorStrategy):
    """Prior strategy for Kuo-Mallick style stochastic search selection."""

    def __init__(self) -> None:
        super().__init__(PriorKind.SNS_NORMAL)

    @property
    def uses_model_indicators(self) -> bool:
        return True

    def initialize(self, p: int, n: int) -> PriorState:
        del n
        tau = 9.0 * np.ones(p)
        return PriorState(
            q=tau.copy(),
            gamma=np.ones(p, dtype=int),
            tau=tau,
            pi0=0.2,
            kappa=1.0,
            lambda_local=np.ones(p),
            xi=1.0,
            nu=np.ones(p),
        )

    def update(
        self,
        *,
        y: np.ndarray,
        x: np.ndarray,
        beta: np.ndarray,
        sigma2: float,
        state: PriorState,
        rng: np.random.Generator,
    ) -> PriorState:
        gamma = np.asarray(state.gamma, dtype=int).copy()
        sigma = np.sqrt(sigma2)

        for j in rng.permutation(beta.shape[0]):
            theta = beta * gamma
            theta_on = theta.copy()
            theta_off = theta.copy()
            theta_on[j] = beta[j]
            theta_off[j] = 0.0

            l0 = log_normal_pdf(0.0, np.sum((y - x @ theta_off) ** 2), sigma)
            l1 = log_normal_pdf(0.0, np.sum((y - x @ theta_on) ** 2), sigma)
            pip = 1.0 / (1.0 + ((1.0 - float(state.pi0)) * float(state.pi0)) * np.exp(l0 - l1))
            gamma[j] = int(rng.binomial(1, safe_clip_probabilities(np.array([pip]))[0]))

        state.gamma = gamma
        state.pi0 = rng.beta(1.0 + np.sum(gamma == 1), 1.0 + np.sum(gamma == 0))
        state.q = np.asarray(state.tau, dtype=float)
        return state
