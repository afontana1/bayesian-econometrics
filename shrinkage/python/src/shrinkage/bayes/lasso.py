"""Bayesian shrinkage models ported from the MATLAB demo scripts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.random import (
    RNG,
    draw_gamma,
    draw_inverse_gamma,
    draw_inverse_gaussian_vector,
    draw_normal,
)
from ..core.transforms import standardize


@dataclass(slots=True)
class PosteriorSummary:
    """Posterior summary returned by the shrinkage regression models.

    Attributes
    ----------
    beta_mean:
        Posterior mean of the regression coefficients.
    sigma2_mean:
        Posterior mean of the observation variance.
    extras:
        Dictionary containing saved draws and model-specific diagnostic
        arrays.
    """

    beta_mean: np.ndarray
    sigma2_mean: float
    extras: dict[str, np.ndarray | float]


@dataclass(slots=True)
class BayesianLassoRegression:
    """Bayesian lasso regression estimated by Gibbs sampling.

    This class mirrors the hierarchy from the original MATLAB demo:

    - Gaussian conditional for regression coefficients
    - inverse-Gaussian conditionals for coefficient-specific local scales
    - Gamma conditional for the global penalty parameter
    - inverse-Gamma conditional for observation variance

    Parameters
    ----------
    nsave:
        Number of posterior draws retained after burn-in.
    nburn:
        Number of burn-in draws discarded before saving.
    r:
        Shape hyperparameter for the global Gamma penalty prior.
    delta:
        Rate hyperparameter for the global Gamma penalty prior.
    standardize_x:
        Whether to standardize predictors before estimation.
    demean_y:
        Whether to mean-center the response before estimation.
    seed:
        Random seed for reproducible sampling.
    """

    nsave: int = 10_000
    nburn: int = 10_000
    r: float = 1.0
    delta: float = 1.78
    standardize_x: bool = True
    demean_y: bool = True
    seed: int | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> PosteriorSummary:
        """Run the Gibbs sampler and return posterior summaries.

        Parameters
        ----------
        x:
            Predictor matrix with shape ``(n_obs, n_features)``.
        y:
            Response vector with shape ``(n_obs,)``.

        Returns
        -------
        PosteriorSummary
            Posterior means plus stored draws in ``extras``.
        """
        rng = RNG(self.seed).create()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if self.standardize_x:
            x = standardize(x)
        if self.demean_y:
            y = y - y.mean()

        t, p = x.shape
        ntot = self.nsave + self.nburn

        beta_draws = np.zeros((self.nsave, p), dtype=float)
        tau2_draws = np.zeros((self.nsave, p), dtype=float)
        lambda2_draws = np.zeros(self.nsave, dtype=float)
        sigma2_draws = np.zeros(self.nsave, dtype=float)

        beta = np.zeros(p, dtype=float)
        tau2 = np.full(p, 4.0, dtype=float)
        lambda2 = 0.1
        sigma2 = 0.1

        xtx = x.T @ x
        xty = x.T @ y

        for irep in range(ntot):
            v_l = np.diag(tau2)
            a = np.linalg.pinv(xtx + np.linalg.pinv(v_l))
            beta = draw_normal(a @ xty, sigma2 * a, rng)

            # Local lasso scales are updated through the inverse-Gaussian
            # scale-mixture representation of the Laplace prior.
            mean_tau2 = np.sqrt((lambda2 * sigma2) / np.maximum(beta * beta, 1e-15))
            var_tau2 = np.full(p, lambda2, dtype=float)
            inv_tau2 = draw_inverse_gaussian_vector(mean_tau2, var_tau2, rng) + 1e-15
            tau2 = 1.0 / inv_tau2

            lambda2 = draw_gamma(p + self.r, 0.5 * float(np.sum(tau2)) + self.delta, rng)
            psi = float((y - x @ beta).T @ (y - x @ beta))
            sigma2 = draw_inverse_gamma(
                (t - 1 + p) / 2.0,
                0.5 * psi + 0.5 * float(beta.T @ np.linalg.pinv(v_l) @ beta),
                rng,
            )

            if irep >= self.nburn:
                idx = irep - self.nburn
                beta_draws[idx] = beta
                tau2_draws[idx] = tau2
                lambda2_draws[idx] = lambda2
                sigma2_draws[idx] = sigma2

        return PosteriorSummary(
            beta_mean=beta_draws.mean(axis=0),
            sigma2_mean=float(sigma2_draws.mean()),
            extras={
                "beta_draws": beta_draws,
                "tau2_draws": tau2_draws,
                "lambda2_draws": lambda2_draws,
                "sigma2_draws": sigma2_draws,
            },
        )


@dataclass(slots=True)
class AdaptiveTPriorRegression:
    """Regression with adaptive heavy-tailed local shrinkage.

    This is the native port of the MATLAB adaptive t-prior demo. It shares
    the same Gaussian coefficient draw as the Bayesian lasso but replaces the
    lasso local-scale update with inverse-Gamma-driven heavy tails.

    Parameters
    ----------
    nsave:
        Number of posterior draws retained after burn-in.
    nburn:
        Number of burn-in draws discarded before saving.
    rho:
        Shape hyperparameter controlling the local-scale prior.
    ksi:
        Rate hyperparameter controlling the local-scale prior.
    standardize_x:
        Whether to standardize predictors before estimation.
    demean_y:
        Whether to mean-center the response before estimation.
    seed:
        Random seed for reproducible sampling.
    """

    nsave: int = 5_000
    nburn: int = 5_000
    rho: float = 4.0
    ksi: float = 0.1
    standardize_x: bool = True
    demean_y: bool = True
    seed: int | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> PosteriorSummary:
        """Run the adaptive t-prior Gibbs sampler.

        Parameters
        ----------
        x:
            Predictor matrix with shape ``(n_obs, n_features)``.
        y:
            Response vector with shape ``(n_obs,)``.

        Returns
        -------
        PosteriorSummary
            Posterior means plus stored draws in ``extras``.
        """
        rng = RNG(self.seed).create()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if self.standardize_x:
            x = standardize(x)
        if self.demean_y:
            y = y - y.mean()

        t, p = x.shape
        ntot = self.nsave + self.nburn
        beta_draws = np.zeros((self.nsave, p), dtype=float)
        tau2_draws = np.zeros((self.nsave, p), dtype=float)
        sigma2_draws = np.zeros(self.nsave, dtype=float)

        beta = np.zeros(p, dtype=float)
        tau2 = np.full(p, 4.0, dtype=float)
        sigma2 = 0.1

        xtx = x.T @ x
        xty = x.T @ y

        for irep in range(ntot):
            v_st = np.diag(tau2)
            a = np.linalg.pinv(xtx + sigma2 * np.linalg.pinv(v_st))
            beta = draw_normal(a @ xty, sigma2 * a, rng)

            for j in range(p):
                tau2_inverse = draw_gamma(self.rho + 0.5, 0.5 * (beta[j] ** 2) + self.ksi, rng)
                tau2[j] = 1.0 / tau2_inverse + 1e-15

            psi = float((y - x @ beta).T @ (y - x @ beta))
            sigma2 = draw_inverse_gamma(0.5 * t, 0.5 * psi, rng)

            if irep >= self.nburn:
                idx = irep - self.nburn
                beta_draws[idx] = beta
                tau2_draws[idx] = tau2
                sigma2_draws[idx] = sigma2

        return PosteriorSummary(
            beta_mean=beta_draws.mean(axis=0),
            sigma2_mean=float(sigma2_draws.mean()),
            extras={
                "beta_draws": beta_draws,
                "tau2_draws": tau2_draws,
                "sigma2_draws": sigma2_draws,
            },
        )
