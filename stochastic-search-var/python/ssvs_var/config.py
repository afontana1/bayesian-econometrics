"""Configuration objects for the SSVS VAR library."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple


@dataclass(frozen=True)
class RegressionPriorConfig:
    """Regression prior settings for unrestricted and restricted coefficients."""

    restricted_mean: float = 0.0
    unrestricted_mean: float = 1.0
    unrestricted_variance: float = 0.1
    unrestricted_regressor_indices: Tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.unrestricted_variance <= 0:
            raise ValueError("unrestricted_variance must be strictly positive.")


@dataclass(frozen=True)
class SSVSPriorConfig:
    """Hyperparameters for the SSVS prior."""

    tau0: float = 0.1
    tau1: float = 9.0
    kappa0: float = 0.1
    kappa1: float = 6.0
    p_inclusion: float = 0.5
    q_inclusion: float = 0.5
    psi_shape: float = 0.01
    psi_rate: float = 0.01

    def __post_init__(self) -> None:
        for name in ("tau0", "tau1", "kappa0", "kappa1", "psi_shape", "psi_rate"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be strictly positive.")
        for name in ("p_inclusion", "q_inclusion"):
            value = getattr(self, name)
            if not 0 < value < 1:
                raise ValueError(f"{name} must lie strictly between 0 and 1.")


@dataclass(frozen=True)
class SamplerConfig:
    """Execution settings for the Gibbs sampler."""

    nsave: int = 10_000
    nburn: int = 10_000
    thin: int = 1
    random_seed: int | None = None
    progress_interval: int = 500

    @property
    def total_iterations(self) -> int:
        """Return the number of Gibbs iterations executed."""

        return self.nsave + self.nburn

    def __post_init__(self) -> None:
        for name in ("nsave", "nburn", "thin", "progress_interval"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be strictly positive.")


def normalize_unrestricted_indices(indices: Sequence[int]) -> Tuple[int, ...]:
    """Normalize and validate unrestricted regressor indices."""

    normalized = tuple(sorted(set(int(index) for index in indices)))
    if any(index < 0 for index in normalized):
        raise ValueError("Unrestricted regressor indices must be non-negative.")
    return normalized
