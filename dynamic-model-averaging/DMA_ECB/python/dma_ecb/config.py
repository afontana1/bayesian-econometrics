from __future__ import annotations

"""Configuration objects for the DMA and single-model workflows.

The defaults mirror the original MATLAB scripts so running the Python CLI
without arguments reproduces the same experiment design.
"""

from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "matlab" / "data_files"


@dataclass(frozen=True)
class DMAConfig:
    """Settings for the full Dynamic Model Averaging run.

    Most fields correspond directly to the switches in `DMA_ECB.m`.
    `lambda_`, `alpha`, and `kappa` are the forgetting factors for
    coefficient drift, model switching, and measurement variance.
    """

    intercept: int = 1
    plag: int = 0
    hlag: int = 0
    stationarity: int = 2
    use_x: int = 3
    use_other: int = 0
    miss_treatment: int = 1
    apply_dma: int = 1
    lambda_: float = 0.99
    alpha: float = 0.90
    kappa: float = 0.95
    forgetting_method: int = 2
    prior_theta: int = 2
    initial_v_0: int = 2
    initial_dma_weights: int = 1
    expert_opinion: int = 2
    h_fore: int = 6
    first_sample_ends: str = "1990.Q4"
    data_dir: Path = DEFAULT_DATA_DIR


@dataclass(frozen=True)
class SingleModelConfig:
    """Settings for the one-model time-varying-parameter demonstration."""

    intercept: int = 1
    plag: int = 0
    hlag: int = 0
    stationarity: int = 2
    use_x: int = 4
    use_other: int = 0
    miss_treatment: int = 1
    lambda_: float = 0.95
    kappa: float = 0.95
    h_fore: int = 6
    first_sample_ends: str = "1990.Q4"
    data_dir: Path = DEFAULT_DATA_DIR
