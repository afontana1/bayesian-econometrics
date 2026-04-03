"""Configuration objects for TVP-VAR estimation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class VPriorChoice(str, Enum):
    """Available prior families for the static coefficient variance."""

    JEFFREYS = "jeffreys"
    INVERSE_GAMMA = "inverse_gamma"


class QPriorChoice(str, Enum):
    """Available prior families for the coefficient state covariance."""

    SIMPLE_DIAGONAL_IG = "simple_diagonal_ig"
    SIMPLE_FULL_IW = "simple_full_iw"
    SHRINKAGE_DIAGONAL_IG = "shrinkage_diagonal_ig"
    SHRINKAGE_FULL_IW = "shrinkage_full_iw"


@dataclass(frozen=True)
class SamplerConfig:
    """Controls the Gibbs sampler run length and reproducibility."""

    n_draws: int = 10_000
    burn_in: int = 1_000
    thin: int = 10
    progress_every: int = 100
    seed: int | None = None

    @property
    def n_saved_draws(self) -> int:
        """Number of posterior draws retained after burn-in and thinning."""

        return self.n_draws // self.thin


@dataclass(frozen=True)
class TvpVarConfig:
    """Structural model settings independent of prior choice."""

    lags: int = 2


@dataclass(frozen=True)
class ShrinkagePriorConfig:
    """Hyperparameters and prior family selections for the shrinkage TVP-VAR."""

    vprior: VPriorChoice = VPriorChoice.INVERSE_GAMMA
    qprior: QPriorChoice = QPriorChoice.SHRINKAGE_FULL_IW
    phi1: float = 10.0
    phi2: float = 1.0
    kappa1: float = 8.0
    kappa2: float = 0.01
    rho1: float = 8.0
    intercept_variance: float = 2.0
    a0_variance_scale: float = 10.0
    sigma0_mean: float = 1.0
    sigma0_variance_scale: float = 10.0
    structural_scale: float = 0.1
    rho2_scale: float = 0.1
    max_diagonal_q: float = 1e-2
