"""Configuration objects for the Dynamic Bayesian Learning pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HyperparameterGrid:
    """Container for the hyperparameter grid explored during model search."""
    intercept_variance: tuple[float, ...] = (0.0, 10.0)
    own_lag_variance: tuple[float, ...] = (0.0, 0.1, 0.5, 0.9)
    cross_lag_variance: tuple[float, ...] = (0.0, 0.1, 0.5, 0.9)
    uip_variance: tuple[float, ...] = (0.0, 1.0)
    int_diff_variance: tuple[float, ...] = (0.0, 1.0)
    stock_growth_variance: tuple[float, ...] = (0.0, 1.0)
    extra_asset_variance_1: tuple[float, ...] = (0.0,)
    extra_asset_variance_2: tuple[float, ...] = (0.0,)
    spillover_variance: tuple[float, ...] = (0.0,)
    oil_variance: tuple[float, ...] = (0.0, 1.0)
    extra_global_variance_1: tuple[float, ...] = (0.0,)
    extra_global_variance_2: tuple[float, ...] = (0.0,)
    delta: tuple[float, ...] = (0.97,)
    lambda_: tuple[float, ...] = (1.0,)
    reserve: tuple[float, ...] = (0.0,)

    def as_arrays(self) -> list[np.ndarray]:
        """Return the grid in the column order expected by the original MATLAB model index."""
        return [
            np.asarray(self.intercept_variance, dtype=float),
            np.asarray(self.own_lag_variance, dtype=float),
            np.asarray(self.cross_lag_variance, dtype=float),
            np.asarray(self.uip_variance, dtype=float),
            np.asarray(self.int_diff_variance, dtype=float),
            np.asarray(self.stock_growth_variance, dtype=float),
            np.asarray(self.extra_asset_variance_1, dtype=float),
            np.asarray(self.extra_asset_variance_2, dtype=float),
            np.asarray(self.spillover_variance, dtype=float),
            np.asarray(self.oil_variance, dtype=float),
            np.asarray(self.extra_global_variance_1, dtype=float),
            np.asarray(self.extra_global_variance_2, dtype=float),
            np.asarray(self.delta, dtype=float),
            np.asarray(self.lambda_, dtype=float),
            np.asarray(self.reserve, dtype=float),
        ]


@dataclass(frozen=True)
class ModelConfig:
    """Top-level runtime configuration for data paths, lag structure, and evaluation settings."""
    data_dir: Path = Path("../matlab/bkks-files/CODE/Data_Store")
    lags: int = 6
    burn_in: int = 114
    alpha_grid: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 0.99, 1.0)
    state_covariance_scale: float = 1.0
    hyperparameters: HyperparameterGrid = field(default_factory=HyperparameterGrid)

    def resolved_data_dir(self, base_dir: Path | None = None) -> Path:
        """Resolve the data directory against an optional repository root."""
        if self.data_dir.is_absolute() or base_dir is None:
            return self.data_dir
        return (base_dir / self.data_dir).resolve()
