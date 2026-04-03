"""Configuration objects for the BVAR library."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FredMDDataConfig:
    """Defines how a FRED-MD style workbook should be loaded and transformed."""

    workbook_path: Path
    sheet_name: str = "DATA"
    panel_size: str = "MEDIUM"
    scale_log_differences_by_100: bool = True


@dataclass(frozen=True)
class MinnesotaPriorConfig:
    """Hyperparameters for the Minnesota-style moments used by SSBCVAR."""

    delta: float = 0.9
    lambda_value: float = 0.1
    theta: float | None = None
    prior_variance: float = 10.0


@dataclass(frozen=True)
class AdaptiveShrinkageConfig:
    """Controls the adaptive shrinkage layer wrapped around Minnesota moments."""

    lambda_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(round(0.01 + 0.02 * i, 2) for i in range(25))
    )
    a_prior: float = 0.1
    b_prior: float = 2.0
    coefficient_prior_code: int = 6
    hyperprior_mode: int = 1
    lambda_override: float | None = None


@dataclass(frozen=True)
class ForecastExperimentConfig:
    """Parameters for recursive pseudo out-of-sample forecasting."""

    lags: int = 5
    horizon: int = 8
    ndraws: int = 1
    standardize: bool = True
    forecast_start_date: str = "1985-01-01"
    series_to_evaluate: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
