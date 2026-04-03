from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import Array, FitSummary
from .base import LinearEstimator


def _normal_logpdf(x: Array, mean: Array, scale: Array) -> Array:
    variance = scale**2
    return -0.5 * (np.log(2.0 * np.pi * variance) + ((x - mean) ** 2) / variance)


@dataclass(slots=True)
class AMPSparseBayesRegressor(LinearEstimator):
    max_iter: int = 1_000
    a: float = 1e-10
    b: float = 1e-10
    a0: float = 0.1
    b0: float = 0.1
    tolerance: float = 1e-10
    coefficients_: Array | None = None
    variances_: Array | None = None
    sigma2_: float | None = None
    shrinkage_: Array | None = None
    n_iter_: int = 0
    name: str = field(default="amp_sbl", init=False)

    def fit(self, features: Array, target: Array) -> "AMPSparseBayesRegressor":
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float).reshape(-1)
        n_obs, n_features = x.shape

        mu_hat = np.zeros(n_features)
        tau_hat = np.ones(n_features)
        s = np.zeros(n_obs)
        alpha = np.ones(n_features)

        sigma2 = np.nan
        for iteration in range(1, self.max_iter + 1):
            z = x @ mu_hat
            tau_p = (x**2) @ tau_hat
            p_hat = z - tau_p * s

            sigma2 = float((2 * self.b0 + (y - z) @ (y - z)) / (2 * self.a0 + n_obs))

            tau_z = (tau_p * sigma2) / (tau_p + sigma2 + 1e-50)
            z_hat = tau_z * (y / sigma2 + p_hat / (tau_p + 1e-50))

            s = (z_hat - p_hat) / (tau_p + 1e-50)
            tau_s = (1.0 - tau_z / (tau_p + 1e-50)) / (tau_p + 1e-50)

            tau_l = (x**2).T @ tau_s
            r_hat = mu_hat + (1.0 / (tau_l + 1e-50)) * (x.T @ s)

            mu_prior = mu_hat.copy()
            mu_hat = (r_hat * tau_l) / (alpha + tau_l + 1e-50)
            tau_hat = 1.0 / (alpha + tau_l + 1e-50)
            alpha = (self.a + 0.5) / (0.5 * (mu_hat**2) + self.b)
            alpha = np.clip(alpha, None, 1e15)

            if np.linalg.norm(mu_hat - mu_prior) <= self.tolerance:
                self.n_iter_ = iteration
                break
        else:
            self.n_iter_ = self.max_iter

        self.coefficients_ = mu_hat
        self.variances_ = tau_hat
        self.sigma2_ = sigma2
        self.shrinkage_ = alpha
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
            diagnostics={"sigma2": self.sigma2_, "n_iter": self.n_iter_, "shrinkage": self.shrinkage_},
        )


@dataclass(slots=True)
class AMPSpikeSlabRegressor(LinearEstimator):
    max_iter: int = 1_000
    alpha: float = 1.0
    inclusion_prior: float = 0.1
    a0: float = 0.1
    b0: float = 0.1
    tolerance: float = 1e-5
    coefficients_: Array | None = None
    variances_: Array | None = None
    sigma2_: float | None = None
    inclusion_probabilities_: Array | None = None
    n_iter_: int = 0
    name: str = field(default="amp_spike_slab", init=False)

    def fit(self, features: Array, target: Array) -> "AMPSpikeSlabRegressor":
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float).reshape(-1)
        n_obs, n_features = x.shape

        mu_hat = np.zeros(n_features)
        tau_hat = np.ones(n_features) / self.alpha
        s = np.zeros(n_obs)
        pip = np.full(n_features, self.inclusion_prior)

        sigma2 = np.nan
        for iteration in range(1, self.max_iter + 1):
            z = x @ mu_hat
            tau_p = (x**2) @ tau_hat
            p_hat = z - tau_p * s

            sigma2 = float((2 * self.b0 + (y - z) @ (y - z)) / (2 * self.a0 + n_obs))

            tau_z = (tau_p * sigma2) / (tau_p + sigma2 + 1e-50)
            z_hat = tau_z * (y / sigma2 + p_hat / (tau_p + 1e-50))

            s = (z_hat - p_hat) / (tau_p + 1e-50)
            tau_s = (1.0 - tau_z / (tau_p + 1e-50)) / (tau_p + 1e-50)

            tau_l = tau_s @ (x**2)
            tau_r = 1.0 / (tau_l + 1e-50)
            r_hat = mu_hat + tau_r * (s @ x)

            log_spike = _normal_logpdf(np.zeros(n_features), mean=r_hat, scale=np.sqrt(tau_r))
            log_slab = _normal_logpdf(np.zeros(n_features), mean=-r_hat, scale=np.sqrt(self.alpha + tau_l))
            odds = ((1.0 - self.inclusion_prior) / self.inclusion_prior) * np.exp(log_spike - log_slab)
            pip = 1.0 / (1.0 + odds)

            nu = 1.0 / (self.alpha + tau_l + 1e-50)
            gamma = (r_hat / (tau_r + 1e-50)) * nu

            mu_prior = mu_hat.copy()
            mu_hat = pip * gamma
            tau_hat = pip * (gamma**2 - pip * gamma**2 + nu)

            if np.linalg.norm(mu_hat - mu_prior) <= self.tolerance:
                self.n_iter_ = iteration
                break
        else:
            self.n_iter_ = self.max_iter

        self.coefficients_ = mu_hat
        self.variances_ = tau_hat
        self.sigma2_ = sigma2
        self.inclusion_probabilities_ = pip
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
            diagnostics={
                "sigma2": self.sigma2_,
                "n_iter": self.n_iter_,
                "inclusion_probabilities": self.inclusion_probabilities_,
            },
        )
