from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class PriorKind(IntEnum):
    STUDENT_T = 1
    LASSO = 2
    HORSESHOE_SLICE = 3
    HORSESHOE_MIXTURE = 4


@dataclass(frozen=True)
class DataGenerationConfig:
    corr: int = 0
    rho: float = 0.4
    hetero: bool = False
    sigma: float = 3.0
    r2: float = 0.4


@dataclass(frozen=True)
class ExperimentConfig:
    n: int = 100
    p: int = 300
    nsave: int = 1000
    nburn: int = 0
    nsim: int = 100
    seed: int = 123
    priors: tuple[PriorKind, ...] = field(
        default_factory=lambda: (
            PriorKind.STUDENT_T,
            PriorKind.LASSO,
            PriorKind.HORSESHOE_SLICE,
            PriorKind.HORSESHOE_MIXTURE,
        )
    )
    data_generation: DataGenerationConfig = field(default_factory=DataGenerationConfig)
