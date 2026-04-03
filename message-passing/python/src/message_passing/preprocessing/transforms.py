from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..types import Array

if TYPE_CHECKING:
    import pandas as pd


def _as_array(values: Array | "pd.Series") -> Array:
    return np.asarray(values, dtype=float).reshape(-1)


@dataclass(slots=True)
class StandardScaler:
    mean_: Array | None = None
    scale_: Array | None = None

    def fit(self, values: Array) -> "StandardScaler":
        self.mean_ = np.mean(values, axis=0)
        self.scale_ = np.std(values, axis=0, ddof=0)
        self.scale_ = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return self

    def transform(self, values: Array) -> Array:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("StandardScaler must be fit before transform.")
        return (values - self.mean_) / self.scale_

    def fit_transform(self, values: Array) -> Array:
        return self.fit(values).transform(values)


@dataclass(slots=True)
class MacroDataTransformer:
    """Approximation of common FRED-MD/FRED-QD style transformations."""

    def transform_series(self, values: Array | "pd.Series", code: int) -> Array:
        series = _as_array(values)
        if code == 1:
            return series
        if code == 2:
            return np.diff(series, prepend=np.nan)
        if code == 3:
            return np.diff(np.diff(series, prepend=np.nan), prepend=np.nan)
        if code == 4:
            return np.log(series)
        if code == 5:
            return np.diff(np.log(series), prepend=np.nan)
        if code == 6:
            return np.diff(np.diff(np.log(series), prepend=np.nan), prepend=np.nan)
        if code == 7:
            return np.diff(series / 100.0, prepend=np.nan)
        raise ValueError(f"Unsupported transform code: {code}")

    def horizon_average(self, values: Array | "pd.Series", horizon: int) -> Array:
        series = _as_array(values)
        result = np.full_like(series, fill_value=np.nan, dtype=float)
        for idx in range(len(series) - horizon):
            result[idx] = np.nanmean(series[idx + 1 : idx + horizon + 1])
        return result

    def winsorize_outliers(self, values: Array | "pd.Series", threshold: float = 4.5) -> Array:
        series = _as_array(values).copy()
        median = np.nanmedian(series)
        deviation = np.nanmedian(np.abs(series - median))
        if deviation == 0 or np.isnan(deviation):
            return series
        z_score = 0.6745 * (series - median) / deviation
        series[z_score > threshold] = median + threshold * deviation / 0.6745
        series[z_score < -threshold] = median - threshold * deviation / 0.6745
        return series
