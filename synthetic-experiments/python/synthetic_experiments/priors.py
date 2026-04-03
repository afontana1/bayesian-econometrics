from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma, pi

import numpy as np

from synthetic_experiments.config import PriorKind


@dataclass
class ContinuousPriorState:
    kind: PriorKind
    q: np.ndarray
    b0: float | None = None
    tau: np.ndarray | float | None = None
    kappa: float | None = None
    xi: float | None = None
    nu: np.ndarray | float | None = None
    lambda_: np.ndarray | None = None


class PriorFactory:
    @staticmethod
    def create(kind: PriorKind, p: int) -> ContinuousPriorState:
        q = 0.01 * np.ones(p)
        if kind == PriorKind.STUDENT_T:
            return ContinuousPriorState(kind=kind, q=q, b0=0.01)
        if kind == PriorKind.LASSO:
            return ContinuousPriorState(kind=kind, q=q, tau=np.ones(p), kappa=1.0)
        if kind == PriorKind.HORSESHOE_SLICE:
            return ContinuousPriorState(
                kind=kind,
                q=q,
                tau=0.1,
                lambda_=0.1 * np.ones(p),
                kappa=1.0,
                xi=1.0,
                nu=np.ones(p),
            )
        if kind == PriorKind.HORSESHOE_MIXTURE:
            return ContinuousPriorState(
                kind=kind,
                q=q,
                kappa=1.0,
                xi=1.0,
                nu=np.ones(p),
            )
        raise ValueError(f"Unsupported prior kind: {kind}")


class ContinuousPriorUpdater:
    def update(
        self,
        state: ContinuousPriorState,
        beta: np.ndarray,
        sigma2: float,
        conjugate: bool,
        rng: np.random.Generator,
    ) -> ContinuousPriorState:
        effective_sigma2 = sigma2 if conjugate else 1.0

        if state.kind == PriorKind.STUDENT_T:
            return self._update_student_t(state, beta, effective_sigma2, rng)
        if state.kind == PriorKind.LASSO:
            return self._update_lasso(state, beta, effective_sigma2, rng)
        if state.kind == PriorKind.HORSESHOE_SLICE:
            return self._update_horseshoe_slice(state, beta, effective_sigma2, rng)
        if state.kind == PriorKind.HORSESHOE_MIXTURE:
            return self._update_horseshoe_mixture(state, beta, effective_sigma2, rng)
        raise ValueError(f"Unsupported prior kind: {state.kind}")

    def _update_student_t(
        self,
        state: ContinuousPriorState,
        beta: np.ndarray,
        sigma2: float,
        rng: np.random.Generator,
    ) -> ContinuousPriorState:
        inv_q = rng.gamma(shape=1.5, scale=1.0 / (state.b0 + (beta**2) / (2.0 * sigma2)))
        state.q = 1.0 / inv_q
        return state

    def _update_lasso(
        self,
        state: ContinuousPriorState,
        beta: np.ndarray,
        sigma2: float,
        rng: np.random.Generator,
    ) -> ContinuousPriorState:
        tau = np.asarray(state.tau, dtype=float)
        lam = rng.gamma(shape=beta.size + 1.0, scale=1.0 / (0.5 * tau.sum() + state.kappa))
        mu = np.sqrt((lam * sigma2) / np.maximum(beta**2, 1e-12))
        tau = 1.0 / _sample_inverse_gaussian(mu, lam, rng)
        state.tau = np.minimum(tau, 1e6)
        state.q = np.asarray(state.tau, dtype=float)
        return state

    def _update_horseshoe_slice(
        self,
        state: ContinuousPriorState,
        beta: np.ndarray,
        sigma2: float,
        rng: np.random.Generator,
    ) -> ContinuousPriorState:
        # The original MATLAB code uses a slice-sampling update that depends on
        # gamma CDF/inverse-CDF routines. This rewrite stays NumPy-only in the
        # current environment, so it keeps the same prior surface while using a
        # stable hierarchical approximation for the global update.
        lambda_ = np.asarray(state.lambda_, dtype=float)
        tau = float(state.tau)

        eta = 1.0 / np.maximum(lambda_**2, 1e-12)
        upsi = rng.uniform(0.0, 1.0 / (1.0 + eta))
        tempps = beta**2 / np.maximum(2.0 * sigma2 * tau**2, 1e-12)
        ub = (1.0 - upsi) / np.maximum(upsi, 1e-12)
        fub = 1.0 - np.exp(-tempps * ub)
        fub = np.maximum(fub, 1e-4)
        up = rng.uniform(0.0, fub)
        eta = -np.log1p(-up) / np.maximum(tempps, 1e-12)
        lambda_ = 1.0 / np.sqrt(np.maximum(eta, 1e-12))

        tempt = np.sum((beta / np.maximum(lambda_, 1e-12)) ** 2) / np.maximum(2.0 * sigma2, 1e-12)
        rate = max(tempt, 1e-12)
        shape = 0.5 * (beta.size + 1.0)
        kappa = 1.0 / rng.gamma(shape=shape, scale=1.0 / rate)
        xi = 1.0 / rng.gamma(shape=1.0, scale=1.0 / (1.0 + 1.0 / kappa))
        nu = 1.0 / rng.gamma(shape=1.0, scale=1.0 / (1.0 + 1.0 / np.maximum(lambda_**2, 1e-12)))

        tau = np.sqrt(max(kappa, 1e-12))
        state.lambda_ = lambda_
        state.tau = tau
        state.kappa = kappa
        state.xi = xi
        state.nu = nu
        state.q = (lambda_ * tau) ** 2
        return state

    def _update_horseshoe_mixture(
        self,
        state: ContinuousPriorState,
        beta: np.ndarray,
        sigma2: float,
        rng: np.random.Generator,
    ) -> ContinuousPriorState:
        nu = np.asarray(state.nu, dtype=float)
        rate = 1.0 / np.maximum(nu, 1e-12) + (beta**2) / np.maximum(2.0 * state.kappa * sigma2, 1e-12)
        lambda_ = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

        rate = 1.0 / state.xi + 0.5 * np.sum(beta**2 / np.maximum(lambda_, 1e-12)) / max(sigma2, 1e-12)
        kappa = 1.0 / rng.gamma(shape=0.5 * (beta.size + 1.0), scale=1.0 / rate)

        rate = 1.0 + 1.0 / np.maximum(lambda_, 1e-12)
        nu = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

        rate = 1.0 + 1.0 / kappa
        xi = 1.0 / rng.gamma(shape=1.0, scale=1.0 / rate)

        state.kappa = kappa
        state.xi = xi
        state.nu = nu
        state.q = kappa * lambda_
        return state


def _sample_inverse_gaussian(
    mu: np.ndarray,
    lam: float,
    rng: np.random.Generator,
) -> np.ndarray:
    v = rng.normal(size=mu.shape) ** 2
    mu2 = mu**2
    x = mu + (mu2 * v) / (2.0 * lam) - (mu / (2.0 * lam)) * np.sqrt(4.0 * mu * lam * v + mu2 * v**2)
    z = rng.uniform(size=mu.shape)
    keep_x = z <= mu / np.maximum(mu + x, 1e-12)
    return np.where(keep_x, x, mu2 / np.maximum(x, 1e-12))


def student_t_pdf(x: float, df: float) -> float:
    log_norm = lgamma((df + 1.0) / 2.0) - lgamma(df / 2.0) - 0.5 * np.log(df * pi)
    log_kernel = -((df + 1.0) / 2.0) * np.log1p((x * x) / df)
    return float(exp(log_norm + log_kernel))
