from __future__ import annotations

"""Data-loading helpers for the preserved MATLAB datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def _base_path() -> Path:
    return Path(__file__).resolve().parents[4]


def load_prior_forecasting_panel(n_cross_sections: int = 10) -> np.ndarray:
    """Load the differenced forecasting panel used by the prior comparison code."""
    data_path = _base_path() / "matlab" / "PVAR_PRIOR" / "data"
    spreads = np.loadtxt(data_path / "spreads.dat")
    ip = np.loadtxt(data_path / "IP.dat")
    bid_ask = np.loadtxt(data_path / "bid_ask.dat")

    spreads = np.diff(spreads, axis=0)
    bid_ask = np.diff(bid_ask, axis=0)
    ip = ip[1:, :]

    y = np.column_stack((spreads[:, :n_cross_sections], ip[:, :n_cross_sections], bid_ask[:, :n_cross_sections]))
    return y - y.mean(axis=0, keepdims=True)


def load_large_pvar_mat() -> dict[str, np.ndarray]:
    """Load the large PVAR `.mat` file into a Python dictionary."""
    path = _base_path() / "matlab" / "LARGE_PVAR" / "data" / "PVARdataEA.mat"
    return loadmat(path)


def load_euro_area_panel() -> pd.DataFrame:
    """Load the Euro Area Excel workbook used by the large-model scripts."""
    path = _base_path() / "matlab" / "LARGE_PVAR" / "data" / "EA_all_data.xlsx"
    return pd.read_excel(path)
