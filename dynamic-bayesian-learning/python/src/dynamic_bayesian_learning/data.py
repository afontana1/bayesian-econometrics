"""Dataset loading helpers for the MATLAB `.mat` replication files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class Dataset:
    """Structured view of the matrices used by the model."""
    y: np.ndarray
    asset_predictors: np.ndarray
    global_predictors: np.ndarray

    @property
    def country_count(self) -> int:
        return int(self.y.shape[1])


def load_dataset(data_dir: Path) -> Dataset:
    """Load the required replication matrices from the MATLAB data store."""
    y = _load_required_matrix(data_dir / "Y.mat", "Y")
    uip = _load_required_matrix(data_dir / "UIP.mat", "UIP")
    int_diff = _load_required_matrix(data_dir / "INT_DIFF.mat", "INT_DIFF")
    stock_growth = _load_required_matrix(data_dir / "STOCK_GROWTH.mat", "STOCK_GROWTH")
    oil = _load_required_matrix(data_dir / "OIL.mat", "OIL")

    asset_predictors = np.hstack([uip, int_diff, stock_growth])
    global_predictors = np.hstack([oil])
    return Dataset(
        y=_as_2d_float(y),
        asset_predictors=_as_2d_float(asset_predictors),
        global_predictors=_as_2d_float(global_predictors),
    )


def _load_required_matrix(path: Path, expected_key: str) -> np.ndarray:
    """Load one named matrix, with a fallback for single-variable MAT files."""
    payload = loadmat(path)
    if expected_key in payload:
        return payload[expected_key]

    keys = [key for key in payload if not key.startswith("__")]
    if len(keys) != 1:
        raise KeyError(f"Could not uniquely identify matrix in {path}. Found keys: {keys}")
    return payload[keys[0]]


def _as_2d_float(matrix: np.ndarray) -> np.ndarray:
    """Normalize loaded matrices to 2D float arrays."""
    array = np.asarray(matrix, dtype=float)
    if array.ndim == 1:
        return array[:, np.newaxis]
    return array
