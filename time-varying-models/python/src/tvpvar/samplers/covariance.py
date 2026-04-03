"""Structural covariance and stochastic-volatility updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.random import inverse_wishart, normal_pdf
from .state_space import ForwardFilterBackwardSampler


@dataclass(frozen=True)
class StructuralPrior:
    """Prior moments for the lower-triangular structural covariance states."""

    mean: np.ndarray
    covariance: np.ndarray


@dataclass(frozen=True)
class SigmaPrior:
    """Prior moments for the log-volatility initial condition."""

    mean: np.ndarray
    covariance: np.ndarray


class CovarianceSampler:
    """Encapsulates Primiceri-style covariance draws."""

    MIXTURE_WEIGHTS = np.array([0.0073, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.2575], dtype=float)
    MIXTURE_MEANS = np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819], dtype=float) - 1.2704
    MIXTURE_VARIANCES = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261], dtype=float)

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._ffbs = ForwardFilterBackwardSampler(rng)

    def draw_a_states(
        self,
        yhat: np.ndarray,
        h2: np.ndarray,
        a0: StructuralPrior,
        sblockdraw: list[np.ndarray],
        s_prmean: list[np.ndarray],
        s_prvar: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Draw time-varying lower-triangular covariance states and their block covariances."""

        t, n_series = yhat.shape
        zc = -yhat.copy()
        sigma2 = np.exp(h2)
        draws: list[np.ndarray] = []
        start = 0

        for equation in range(1, n_series):
            state_dim = equation
            observations = yhat[:, equation].reshape(t, 1)
            design = np.zeros((t, 1, state_dim), dtype=float)
            for time in range(t):
                design[time, 0, :] = zc[time, :equation]
            observation_covariances = sigma2[:, equation].reshape(t, 1, 1)
            prior_slice = slice(start, start + state_dim)
            state_draws, _ = self._ffbs.sample(
                observations=observations,
                design_matrices=design,
                observation_covariances=observation_covariances,
                state_covariance=sblockdraw[equation - 1],
                prior_mean=a0.mean[prior_slice],
                prior_covariance=a0.covariance[prior_slice, prior_slice],
            )
            draws.append(state_draws.T)
            start += state_dim

        at_draw = np.vstack(draws) if draws else np.zeros((0, t), dtype=float)
        innovations = np.diff(at_draw, axis=1).T if at_draw.size else np.zeros((t - 1, 0), dtype=float)
        sse = innovations.T @ innovations if innovations.size else np.zeros((0, 0), dtype=float)

        new_blocks: list[np.ndarray] = []
        start = 0
        for equation in range(1, n_series):
            block_dim = equation
            stop = start + block_dim
            block_sse = sse[start:stop, start:stop]
            scale = block_sse + s_prmean[equation - 1]
            new_blocks.append(inverse_wishart(df=t + s_prvar[equation - 1], scale=scale, rng=self._rng))
            start = stop

        return at_draw, new_blocks

    def draw_sigma_states(
        self,
        yhat: np.ndarray,
        cap_a_t: np.ndarray,
        h2: np.ndarray,
        sig2: np.ndarray,
        sigma_prior: SigmaPrior,
        rho1: float,
        rho2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw log-volatility states and their random-walk innovation variances."""

        t, n_series = yhat.shape
        transformed = np.zeros((t, n_series), dtype=float)
        for time in range(t):
            structural_residual = cap_a_t[time] @ yhat[time]
            transformed[time] = np.log(structural_residual**2 + 1e-6)

        new_h2 = h2.copy()
        for series in range(n_series):
            new_h2[:, series] = self._draw_univariate_sv(
                transformed[:, series],
                h2[:, series],
                sig2[series],
                sigma_prior.mean[series],
                sigma_prior.covariance[series, series],
            )

        innovations = np.diff(new_h2, axis=0)
        shape = rho1 + t - 1
        scale = rho2 + np.sum(innovations**2, axis=0)
        sig2_draw = 1.0 / self._rng.gamma(shape=shape / 2.0, scale=2.0 / scale)
        return new_h2, sig2_draw

    def _draw_univariate_sv(
        self,
        y_star: np.ndarray,
        h: np.ndarray,
        sig: float,
        sigma_prior_mean: float,
        sigma_prior_variance: float,
    ) -> np.ndarray:
        """Draw a stochastic-volatility random-walk state path via mixture augmentation."""

        t = h.shape[0]
        std = np.sqrt(self.MIXTURE_VARIANCES)
        weights = self.MIXTURE_WEIGHTS * normal_pdf(
            y_star[:, None],
            h[:, None] + self.MIXTURE_MEANS[None, :],
            std[None, :],
        )
        weights = weights / weights.sum(axis=1, keepdims=True)
        uniforms = self._rng.random(t)[:, None]
        cumulative = np.cumsum(weights, axis=1)
        mixture_state = (uniforms > cumulative).sum(axis=1)

        adjusted = y_star - self.MIXTURE_MEANS[mixture_state]
        design = np.ones((t, 1, 1), dtype=float)
        observation_covariances = self.MIXTURE_VARIANCES[mixture_state].reshape(t, 1, 1)
        states, _ = self._ffbs.sample(
            observations=adjusted.reshape(t, 1),
            design_matrices=design,
            observation_covariances=observation_covariances,
            state_covariance=np.array([[sig]], dtype=float),
            prior_mean=np.array([sigma_prior_mean], dtype=float),
            prior_covariance=np.array([[sigma_prior_variance]], dtype=float),
        )
        return states[:, 0]

