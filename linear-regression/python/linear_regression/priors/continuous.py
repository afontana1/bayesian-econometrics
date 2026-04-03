"""Continuous shrinkage prior implementations."""

from __future__ import annotations

import math

import numpy as np

from ..models import PriorKind, PriorState
from ..samplers import sample_inverse_gaussian
from .base import PriorStrategy


class ContinuousPriorStrategy(PriorStrategy):
    """Prior strategy for continuous shrinkage models without selection indicators."""

    @property
    def uses_model_indicators(self) -> bool:
        return False

    def initialize(self, p: int, n: int) -> PriorState:
        del n
        q = 0.01 * np.ones(p)
        if self.prior_kind == PriorKind.STUDENT_T:
            return PriorState(q=q)
        if self.prior_kind == PriorKind.BAYESIAN_LASSO:
            return PriorState(q=q, tau=np.ones(p), kappa=3.0)
        if self.prior_kind == PriorKind.HORSESHOE_SLICE:
            return PriorState(q=q, tau=0.1, lambda_local=0.1 * np.ones(p))
        if self.prior_kind == PriorKind.HORSESHOE_MIXTURE:
            return PriorState(q=q, kappa=1.0, xi=1.0, nu=np.ones(p), lambda_local=np.ones(p))
        raise ValueError(f"Unsupported continuous prior: {self.prior_kind}")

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

        if self.prior_kind == PriorKind.STUDENT_T:
            inv_q = rng.gamma(shape=1.5, scale=1.0 / (0.01 + (beta**2) / (2.0 * sigma2)))
            state.q = 1.0 / inv_q
            return state

        if self.prior_kind == PriorKind.BAYESIAN_LASSO:
            tau = np.asarray(state.tau, dtype=float)
            lam = rng.gamma(shape=beta.shape[0] + 1.0, scale=1.0 / (0.5 * np.sum(tau) + float(state.kappa)))
            means = np.sqrt(np.divide(lam * sigma2, np.maximum(beta**2, 1e-12)))
            tau = np.minimum(1.0 / sample_inverse_gaussian(rng, means, lam), 1e6)
            state.tau = tau
            state.q = tau
            return state

        if self.prior_kind == PriorKind.HORSESHOE_SLICE:
            lambda_local = np.asarray(state.lambda_local, dtype=float)
            tau_global = float(state.tau)

            eta = 1.0 / np.maximum(lambda_local**2, 1e-12)
            u_psi = rng.uniform(0.0, 1.0 / (1.0 + eta))
            temp_ps = beta**2 / np.maximum(2.0 * sigma2 * tau_global**2, 1e-12)
            ub = (1.0 - u_psi) / np.maximum(u_psi, 1e-12)
            fub = 1.0 - np.exp(-temp_ps * ub)
            fub = np.maximum(fub, 1e-4)
            u = rng.uniform(0.0, fub)
            eta = -np.log1p(-u) / np.maximum(temp_ps, 1e-12)
            lambda_local = 1.0 / np.sqrt(np.maximum(eta, 1e-12))

            temp_t = np.sum((beta / np.maximum(lambda_local, 1e-12)) ** 2) / max(2.0 * sigma2, 1e-12)
            tau_global = math.sqrt(
                1.0 / rng.gamma(shape=(beta.shape[0] + 1.0) / 2.0, scale=1.0 / max(temp_t, 1e-12))
            )

            state.lambda_local = lambda_local
            state.tau = tau_global
            state.q = (lambda_local * tau_global) ** 2
            return state

        if self.prior_kind == PriorKind.HORSESHOE_MIXTURE:
            kappa = float(state.kappa)
            xi = float(state.xi)
            nu = np.asarray(state.nu, dtype=float)

            rate = 1.0 / np.maximum(nu, 1e-12) + (beta**2) / max(2.0 * kappa * sigma2, 1e-12)
            lambda_local = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

            rate = 1.0 / max(xi, 1e-12) + (0.5 / sigma2) * np.sum(beta**2 / np.maximum(lambda_local, 1e-12))
            kappa = 1.0 / rng.gamma(shape=(beta.shape[0] + 1.0) / 2.0, scale=1.0 / rate)

            rate = 1.0 + 1.0 / np.maximum(lambda_local, 1e-12)
            nu = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

            rate = 1.0 + 1.0 / max(kappa, 1e-12)
            xi = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

            state.kappa = kappa
            state.xi = xi
            state.nu = nu
            state.lambda_local = lambda_local
            state.q = kappa * lambda_local
            return state

        raise ValueError(f"Unsupported continuous prior: {self.prior_kind}")
