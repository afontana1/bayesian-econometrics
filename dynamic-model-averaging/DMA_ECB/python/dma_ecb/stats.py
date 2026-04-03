from __future__ import annotations

"""Forecast evaluation helpers."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForecastStats:
    """Aggregate error metrics matching the MATLAB summary output."""

    mafe_sum: float
    msfe_root_sum: float
    bias_sum: float


def compute_forecast_stats(y_t: np.ndarray, forecast: np.ndarray, h_fore: int, t0: int) -> ForecastStats:
    """Compute MAFE, root-summed MSFE, and bias over the evaluation sample."""

    errors = y_t[h_fore:] - forecast[: y_t.shape[0] - h_fore]
    mafe = np.abs(errors)
    msfe = errors**2
    bias = errors
    start = t0 + 1
    return ForecastStats(
        mafe_sum=float(mafe[start:].sum()),
        msfe_root_sum=float(np.sqrt(msfe[start:].sum())),
        bias_sum=float(bias[start:].sum()),
    )
