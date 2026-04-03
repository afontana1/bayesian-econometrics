"""Shared enums and dataclasses used across the Python rewrite."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class PriorKind(IntEnum):
    """Enumeration of the supported prior formulations."""

    STUDENT_T = 1
    BAYESIAN_LASSO = 2
    HORSESHOE_SLICE = 3
    HORSESHOE_MIXTURE = 4
    SSVS_NORMAL = 5
    SSVS_STUDENT = 6
    SSVS_LASSO = 7
    SNS_LASSO = 8
    SSVS_HORSESHOE = 9
    SNS_NORMAL = 10


@dataclass(slots=True)
class RegressionGeneratorOptions:
    """Options controlling the synthetic regression data-generating process."""

    sparse: bool = True
    q: float = 0.1
    corr: int = 0
    rho: float = 0.0
    distr: int = 0
    hetero: int = 0
    sigma: float = 0.1
    preserve_matlab_single_signal: bool = True


@dataclass(slots=True)
class RegressionData:
    """Generated regression dataset and its ground-truth parameters."""

    y: np.ndarray
    x: np.ndarray
    beta_true: np.ndarray
    sigma2_true: np.ndarray | float
    disturbance: np.ndarray


@dataclass(slots=True)
class MCMCConfig:
    """Configuration for burn-in, saved draws, and progress reporting."""

    nsave: int
    nburn: int
    progress_every: int = 500

    @property
    def total_draws(self) -> int:
        return self.nsave + self.nburn


@dataclass(slots=True)
class PosteriorSamples:
    """Stored posterior draws returned by the samplers."""

    beta_draws: np.ndarray
    sigma2_draws: np.ndarray
    gamma_draws: np.ndarray | None = None
    pi0_draws: np.ndarray | None = None


@dataclass(slots=True)
class PriorState:
    """Mutable state carried by the selected prior across Gibbs iterations."""

    q: np.ndarray
    gamma: np.ndarray | None = None
    pi0: float | None = None
    tau0: np.ndarray | float | None = None
    tau1: np.ndarray | float | None = None
    tau: np.ndarray | float | None = None
    kappa: float | None = None
    xi: float | None = None
    nu: np.ndarray | float | None = None
    lambda_local: np.ndarray | float | None = None
