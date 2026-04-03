from __future__ import annotations

import numpy as np

from ..types import Array


def lag_matrix(values: Array, n_lags: int) -> Array:
    """Builds a simple lag matrix with NaN padding."""

    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    rows, cols = matrix.shape
    lagged = np.full((rows, cols * n_lags), np.nan)
    for lag in range(1, n_lags + 1):
        lagged[lag:, (lag - 1) * cols : lag * cols] = matrix[:-lag]
    return lagged
