from __future__ import annotations

"""Shared preparation logic for panel-VAR estimators."""

from dataclasses import dataclass

import numpy as np

from ..config import GibbsSamplingConfig, PanelVARSpec
from ..core.design import create_rhs_noint, lag_matrix


@dataclass(slots=True)
class PanelVARPreparedData:
    """Canonical representation of a panel VAR regression problem.

    This object centralizes the transformed matrices needed by multiple
    estimators so the data-preparation logic is not duplicated across priors.
    """

    x: np.ndarray
    y_vec: np.ndarray
    x_original: np.ndarray
    y_matrix: np.ndarray
    x_t: np.ndarray
    t: int
    dimension: int
    n_coefficients: int
    coefficients_per_equation: int


class GibbsEstimatorSupport:
    """Base support class for estimators that consume panel-VAR design matrices."""

    def __init__(self, spec: PanelVARSpec, sampling: GibbsSamplingConfig):
        self.spec = spec
        self.sampling = sampling
        self.rng = np.random.default_rng(sampling.seed)

    def prepare(self, y_raw: np.ndarray) -> PanelVARPreparedData:
        """Transform raw panel observations into regression-ready matrices."""
        t_raw, ng = y_raw.shape
        if ng != self.spec.dimension:
            raise ValueError(f"Expected {self.spec.dimension} columns, got {ng}.")

        y_lag = lag_matrix(y_raw, self.spec.lags)
        n = self.spec.lags * ng * ng
        k = self.spec.lags * ng
        x_original = y_lag[self.spec.lags :, :]
        x = np.kron(np.eye(ng), x_original)
        y_matrix = y_raw[self.spec.lags :, :]
        y_vec = y_matrix.reshape(-1, order="F")
        x_t, _ = create_rhs_noint(y_raw, ng, self.spec.lags, t_raw)
        return PanelVARPreparedData(
            x=x,
            y_vec=y_vec,
            x_original=x_original,
            y_matrix=y_matrix,
            x_t=x_t,
            t=t_raw - self.spec.lags,
            dimension=ng,
            n_coefficients=n,
            coefficients_per_equation=k,
        )
