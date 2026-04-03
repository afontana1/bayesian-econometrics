from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import Array, FitSummary
from .base import LinearEstimator


@dataclass(slots=True)
class SSVSRegressor(LinearEstimator):
    n_draws: int = 500
    n_burn: int = 250
    tau_0: float = 0.001
    tau_1: float = 4.0
    prior_inclusion: float = 0.5
    random_state: int | None = None
    coefficients_: Array | None = None
    variances_: Array | None = None
    sigma2_: float | None = None
    inclusion_probabilities_: Array | None = None
    name: str = field(default="ssvs", init=False)

    def fit(self, features: Array, target: Array) -> "SSVSRegressor":
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float).reshape(-1)
        n_obs, n_features = x.shape
        rng = np.random.default_rng(self.random_state)

        total_draws = self.n_draws + self.n_burn
        beta = np.zeros(n_features)
        gamma = np.ones(n_features, dtype=int)
        sigma2 = 0.1
        prior_probs = np.full(n_features, self.prior_inclusion)

        beta_draws = np.zeros((self.n_draws, n_features))
        gamma_draws = np.zeros((self.n_draws, n_features))
        sigma2_draws = np.zeros(self.n_draws)

        ftau_0 = (1.0 / self.tau_0) ** 2
        ftau_1 = (1.0 / self.tau_1) ** 2

        for draw in range(total_draws):
            precision_diag = np.where(gamma == 1, ftau_1, ftau_0)
            posterior_precision = (x.T @ x) / sigma2 + np.diag(precision_diag)
            posterior_cov = np.linalg.inv(posterior_precision)
            posterior_mean = posterior_cov @ ((x.T @ y) / sigma2)
            beta = rng.multivariate_normal(posterior_mean, posterior_cov)

            spike_density = np.exp(-0.5 * (beta / self.tau_0) ** 2) / self.tau_0
            slab_density = np.exp(-0.5 * (beta / self.tau_1) ** 2) / self.tau_1
            posterior_inclusion = ((1.0 - prior_probs) * slab_density) / (
                prior_probs * spike_density + (1.0 - prior_probs) * slab_density + 1e-50
            )
            gamma = rng.binomial(1, posterior_inclusion)

            shape = (0.01 + n_obs) / 2.0
            scale = 0.5 * (0.01 + (y - x @ beta) @ (y - x @ beta))
            sigma2 = 1.0 / rng.gamma(shape, 1.0 / scale)

            if draw >= self.n_burn:
                idx = draw - self.n_burn
                beta_draws[idx] = beta
                gamma_draws[idx] = gamma
                sigma2_draws[idx] = sigma2

        self.coefficients_ = beta_draws.mean(axis=0)
        self.variances_ = beta_draws.var(axis=0)
        self.sigma2_ = float(sigma2_draws.mean())
        self.inclusion_probabilities_ = gamma_draws.mean(axis=0)
        return self

    def predict(self, features: Array) -> Array:
        if self.coefficients_ is None:
            raise ValueError("Estimator must be fit before prediction.")
        return np.asarray(features, dtype=float) @ self.coefficients_

    def summary(self) -> FitSummary:
        if self.coefficients_ is None:
            raise ValueError("Estimator must be fit before summary.")
        return FitSummary(
            estimator_name=self.name,
            coefficients=self.coefficients_,
            variance=self.variances_,
            diagnostics={"sigma2": self.sigma2_, "inclusion_probabilities": self.inclusion_probabilities_},
        )
