"""Coefficient and shrinkage updates for the shrinkage TVP-VAR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import QPriorChoice
from ..utils.random import inverse_wishart, multivariate_normal
from .state_space import ForwardFilterBackwardSampler


@dataclass(frozen=True)
class StaticCoefficientPosterior:
    """Posterior moments for the baseline coefficient vector."""

    mean: np.ndarray
    covariance: np.ndarray
    draw: np.ndarray


class CoefficientSampler:
    """Encapsulates draws for baseline coefficients, state paths, and `Q`."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._ffbs = ForwardFilterBackwardSampler(rng)

    def draw_initial_condition(
        self,
        y: np.ndarray,
        z_blocks: np.ndarray,
        alpha_paths: np.ndarray,
        covariance_paths: np.ndarray,
        alpha_prior_mean: np.ndarray,
        alpha_prior_precision: np.ndarray,
    ) -> StaticCoefficientPosterior:
        """Draw the static baseline coefficient vector conditional on the state path."""

        n_time = y.shape[0]
        m = alpha_prior_mean.size
        zsz = np.zeros((m, m), dtype=float)
        zsy = np.zeros(m, dtype=float)
        for t in range(n_time):
            z_t = z_blocks[t]
            y_t = y[t] - z_t @ alpha_paths[:, t]
            precision_term = z_t.T @ np.linalg.inv(covariance_paths[t])
            zsz += precision_term @ z_t
            zsy += precision_term @ y_t
        posterior_covariance = np.linalg.inv(alpha_prior_precision + zsz)
        posterior_mean = posterior_covariance @ (alpha_prior_precision @ alpha_prior_mean + zsy)
        draw = multivariate_normal(posterior_mean, posterior_covariance, self._rng)
        return StaticCoefficientPosterior(mean=posterior_mean, covariance=posterior_covariance, draw=draw)

    def draw_time_varying_coefficients(
        self,
        y: np.ndarray,
        z_blocks: np.ndarray,
        covariance_paths: np.ndarray,
        alpha_draw: np.ndarray,
        q_draw: np.ndarray,
    ) -> np.ndarray:
        """Draw the random-walk coefficient path conditional on the static baseline."""

        adjusted = np.stack([y[t] - z_blocks[t] @ alpha_draw for t in range(y.shape[0])], axis=0)
        state_draws, _ = self._ffbs.sample(
            observations=adjusted,
            design_matrices=z_blocks,
            observation_covariances=covariance_paths,
            state_covariance=q_draw,
            prior_mean=np.zeros(alpha_draw.size, dtype=float),
            prior_covariance=np.zeros((alpha_draw.size, alpha_draw.size), dtype=float),
        )
        return state_draws.T

    def draw_tau2_inverse_gamma(
        self,
        alpha_draw: np.ndarray,
        n_series: int,
        lags: int,
        phi1: float,
        phi2: float,
        intercept_variance: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw hierarchical coefficient variances under the inverse-gamma prior."""

        shape = 0.5 + phi1
        lag_scales = np.concatenate(
            [np.ones(n_series), np.kron(1.0 / (np.arange(1, lags + 1, dtype=float) ** 2), np.ones(n_series * n_series))]
        )
        scale = 0.5 * (alpha_draw**2) + phi2 * lag_scales
        tau2 = 1.0 / self._rng.gamma(shape=shape, scale=1.0 / scale)
        tau2 = np.clip(tau2, 1e-10, 2.0)
        prior_variance = np.diag(tau2)
        prior_variance[:n_series, :n_series] = intercept_variance * np.eye(n_series)
        prior_precision = np.linalg.inv(prior_variance)
        return tau2, prior_precision

    def draw_tau2_jeffreys(
        self,
        alpha_draw: np.ndarray,
        n_series: int,
        intercept_variance: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Approximate the Jeffreys-style local variance update used in the MATLAB code."""

        tau2 = np.maximum(alpha_draw**2, 1e-10)
        prior_variance = np.diag(tau2)
        prior_variance[:n_series, :n_series] = intercept_variance * np.eye(n_series)
        prior_precision = np.linalg.inv(prior_variance)
        return tau2, prior_precision

    def draw_q(
        self,
        alpha_paths: np.ndarray,
        tau2: np.ndarray,
        n_series: int,
        lags: int,
        kappa1: float,
        kappa2: float,
        qprior: QPriorChoice,
        max_diagonal_q: float,
    ) -> np.ndarray:
        """Draw the state covariance for the coefficient random walk."""

        innovations = np.diff(alpha_paths, axis=1).T
        sse = innovations.T @ innovations
        lag_scales = np.concatenate(
            [np.ones(n_series), np.kron(1.0 / (np.arange(1, lags + 1, dtype=float) ** 4), np.ones(n_series * n_series))]
        )

        if qprior is QPriorChoice.SIMPLE_DIAGONAL_IG:
            shape = 0.5 * innovations.shape[0] + kappa1
            scale = 0.5 * np.diag(sse) + kappa2 * lag_scales
            diagonal = 1.0 / self._rng.gamma(shape=shape, scale=1.0 / scale)
            diagonal = np.minimum(diagonal, max_diagonal_q)
            return np.diag(diagonal)

        if qprior is QPriorChoice.SHRINKAGE_DIAGONAL_IG:
            shape = 0.5 * innovations.shape[0] + kappa1
            scale = 0.5 * np.diag(sse) + kappa2 * lag_scales * tau2
            diagonal = 1.0 / self._rng.gamma(shape=shape, scale=1.0 / scale)
            diagonal = np.minimum(diagonal, max_diagonal_q)
            return np.diag(diagonal)

        if qprior is QPriorChoice.SIMPLE_FULL_IW:
            scale = sse + kappa2 * np.diag(lag_scales)
            return inverse_wishart(df=innovations.shape[0] + kappa1, scale=scale, rng=self._rng)

        if qprior is QPriorChoice.SHRINKAGE_FULL_IW:
            scale = sse + (kappa2 * np.diag(lag_scales)) @ np.diag(tau2)
            return inverse_wishart(df=innovations.shape[0] + kappa1, scale=scale, rng=self._rng)

        raise ValueError(f"Unsupported Q prior: {qprior}")
