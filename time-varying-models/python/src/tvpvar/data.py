"""Data-loading and design-matrix utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """Simple container for analysis-ready model inputs."""

    values: np.ndarray
    labels: np.ndarray | None = None


def lag_matrix(y: np.ndarray, lags: int) -> np.ndarray:
    """Return a MATLAB-style lag matrix for a `T x p` array."""

    t, p = y.shape
    out = np.zeros((t, p * lags), dtype=float)
    for lag in range(1, lags + 1):
        out[lag:, (lag - 1) * p : lag * p] = y[:-lag]
    return out


def create_rhs(lagged_y: np.ndarray, n_series: int, lags: int, n_obs: int) -> tuple[np.ndarray, int]:
    """Create the stacked block design matrix used by the TVP-VAR state equation."""

    n_coefficients = n_series + lags * (n_series**2)
    x_t = np.zeros(((n_obs - lags) * n_series, n_coefficients), dtype=float)
    eye = np.eye(n_series)
    for index in range(n_obs - lags):
        z_temp = eye
        for lag in range(lags):
            x_temp = lagged_y[index, lag * n_series : (lag + 1) * n_series]
            z_temp = np.hstack((z_temp, np.kron(eye, x_temp)))
        x_t[index * n_series : (index + 1) * n_series, :] = z_temp
    return x_t, n_coefficients


def load_txt_matrix(path: Path | str) -> np.ndarray:
    """Load a whitespace-delimited numeric matrix from disk."""

    return np.loadtxt(Path(path), dtype=float)


def load_korobilis_shrinkage_dataset(path: Path | str, start_row: int = 44) -> Dataset:
    """Load the MATLAB `y2.dat` dataset used by the shrinkage TVP-VAR example."""

    values = load_txt_matrix(path)
    return Dataset(values=values[start_row:, :], labels=None)


def maybe_load_mat_labels(path: Path | str, variable_name: str = "yearlab") -> np.ndarray | None:
    """Load labels from a MATLAB `.mat` file if SciPy is available."""

    try:
        from scipy.io import loadmat  # type: ignore
    except Exception:
        return None

    data = loadmat(Path(path))
    if variable_name not in data:
        return None
    return np.asarray(data[variable_name]).reshape(-1)


def to_numpy_2d(values: Iterable[Iterable[float]] | np.ndarray) -> np.ndarray:
    """Normalize input observations into a `T x p` floating-point array."""

    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("Expected a 2D observation matrix with shape (T, p).")
    return array

