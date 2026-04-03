"""Base model building blocks shared by estimator implementations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import create_rhs, lag_matrix, to_numpy_2d


@dataclass(frozen=True)
class PreparedTvpVarData:
    """Prepared observation and design objects used by the Gibbs sampler."""

    y: np.ndarray
    z_blocks: np.ndarray
    t: int
    p: int
    m: int


def prepare_tvp_var_data(y: np.ndarray, lags: int) -> PreparedTvpVarData:
    """Construct stacked regressors and aligned observations for the TVP-VAR."""

    values = to_numpy_2d(y)
    t_raw, n_series = values.shape
    y_lag = lag_matrix(values, lags)[lags:, :]
    z, n_coefficients = create_rhs(y_lag, n_series, lags, t_raw)
    y_aligned = values[lags:, :]
    n_time = y_aligned.shape[0]
    z_blocks = z.reshape(n_time, n_series, n_coefficients)
    return PreparedTvpVarData(y=y_aligned, z_blocks=z_blocks, t=n_time, p=n_series, m=n_coefficients)

