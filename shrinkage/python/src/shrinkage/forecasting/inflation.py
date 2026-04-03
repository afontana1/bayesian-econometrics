"""Shared inflation-forecast data preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.transforms import mlag2, standardize, transx, yfcst


@dataclass(slots=True)
class InflationDataset:
    """Prepared regression inputs for an inflation-forecasting exercise.

    Attributes
    ----------
    y:
        In-sample target vector.
    z:
        In-sample regressor matrix.
    z_fore:
        Forecast-period regressor vector.
    y_fore:
        Held-out target value aligned with ``z_fore``.
    normalization:
        Scale factor from the in-sample target used by the original scripts.
    """

    y: np.ndarray
    z: np.ndarray
    z_fore: np.ndarray
    y_fore: float
    normalization: float


def load_dat_column(path: str | Path) -> np.ndarray:
    """Load a plain-text numeric series from a MATLAB-era ``.dat`` file.

    Parameters
    ----------
    path:
        File path to the series.

    Returns
    -------
    np.ndarray
        One-dimensional numeric series.
    """
    return np.loadtxt(path, dtype=float)


def prepare_inflation_regression(
    target_path: str | Path,
    predictors: list[str | Path],
    tcode: np.ndarray,
    horizon: int,
    lags: int,
) -> InflationDataset:
    """Prepare lagged inflation-regression inputs from raw series files.

    This consolidates the repeated data-wrangling logic that appeared in the
    TVP inflation forecasting scripts.

    Parameters
    ----------
    target_path:
        Path to the target inflation series.
    predictors:
        Paths to the predictor series.
    tcode:
        Transformation-code vector aligned with ``predictors``.
    horizon:
        Forecast horizon in periods.
    lags:
        Number of autoregressive lags to include for the target.

    Returns
    -------
    InflationDataset
        Structured regression inputs for a forecasting model.
    """
    target = load_dat_column(target_path)
    y_raw_full = yfcst(target, 5, horizon)[:-horizon]
    y_raw_lags = transx(target, 5)

    x_data = np.column_stack([load_dat_column(path) for path in predictors])
    _ = np.column_stack([transx(x_data[:, i], int(tcode[i])) for i in range(x_data.shape[1])])

    traw = y_raw_full.shape[0]
    if lags > 0:
        ylag = y_raw_lags.reshape(-1, 1)
        if lags > 1:
            ylag = np.column_stack([ylag, mlag2(y_raw_lags.reshape(-1, 1), lags - 1)])
    else:
        ylag = np.empty((traw, 0), dtype=float)

    x = np.column_stack([np.ones(traw - lags), ylag[lags:traw]])
    x_std = np.column_stack([x[:, :1], standardize(x[:, 1:])]) if x.shape[1] > 1 else x
    y = y_raw_full[lags:]
    t = len(y) - horizon
    return InflationDataset(
        y=y[:t],
        z=x_std[:t],
        z_fore=x_std[t + horizon - 1],
        y_fore=float(y[t + horizon - 1]),
        normalization=float(np.std(y[:t])),
    )
