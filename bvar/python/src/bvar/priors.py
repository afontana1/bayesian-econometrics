"""Prior builders for Bayesian VAR models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar.config import MinnesotaPriorConfig


@dataclass(frozen=True)
class MinnesotaMoments:
    """Posterior-like prior moments for one equation in the VAR."""

    mean: np.ndarray
    variance: np.ndarray


class MinnesotaPriorBuilder:
    """Build Minnesota-style moments equation by equation."""

    def __init__(self, config: MinnesotaPriorConfig):
        self.config = config

    def build(self, y: np.ndarray, x: np.ndarray, lags: int, equation_index: int) -> MinnesotaMoments:
        """Construct the prior mean and diagonal variance used by SSBCVAR."""

        t_obs, n_series = y.shape
        n_coefficients = n_series * lags + 1
        sigma = np.zeros(n_series, dtype=float)
        for variable_index in range(n_series):
            yy = y[:, variable_index]
            xx = np.column_stack([np.ones(t_obs), x[:, equation_index :: n_series]])
            beta = np.linalg.lstsq(xx, yy, rcond=None)[0]
            resid = yy - xx @ beta
            sigma[variable_index] = (resid @ resid) / max(t_obs - lags - 1, 1)

        prior_mean = np.zeros(n_coefficients + n_series, dtype=float)
        prior_variance = np.full(n_coefficients + n_series, self.config.prior_variance, dtype=float)

        theta = self.config.theta if self.config.theta is not None else 0.0
        for lag in range(1, lags + 1):
            for variable_index in range(n_series):
                idx = 1 + (lag - 1) * n_series + variable_index
                if variable_index == equation_index and lag == 1:
                    prior_mean[idx] = self.config.delta
                scale = self.config.lambda_value if variable_index == equation_index else self.config.lambda_value * theta
                prior_variance[idx] = (scale / (lag**2)) * (sigma[variable_index] / sigma[equation_index])

        return MinnesotaMoments(mean=prior_mean, variance=prior_variance)

    def build_with_lambda(
        self,
        y: np.ndarray,
        x: np.ndarray,
        lags: int,
        equation_index: int,
        lambda_value: float,
    ) -> MinnesotaMoments:
        """Return Minnesota moments using an alternate lambda on the same structure."""

        override_config = MinnesotaPriorConfig(
            delta=self.config.delta,
            lambda_value=lambda_value,
            theta=self.config.theta,
            prior_variance=self.config.prior_variance,
        )
        return MinnesotaPriorBuilder(override_config).build(y=y, x=x, lags=lags, equation_index=equation_index)
