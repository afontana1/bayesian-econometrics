"""Data-loading helpers for the converted CSV assets.

The runtime code uses CSV exports under ``python/data`` so the forecasting
package no longer depends on MAT/DAT files during normal use. The original
MATLAB files remain under ``matlab/`` only as source archives.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import PYTHON_ROOT


CSV_DATA_ROOT = PYTHON_ROOT / "data"


def _read_string_csv(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        return [row[0].strip() for row in reader if row]


@dataclass(slots=True)
class MatlabDataset:
    """Normalized view of the converted project datasets."""

    uk_data: np.ndarray
    yearlab: list[str]
    names_x: list[str]
    names_x11: list[str]
    prices: np.ndarray


def load_root_dataset(data_root: Path = CSV_DATA_ROOT) -> MatlabDataset:
    """Load the shared UK forecasting dataset from CSV."""

    uk_data = np.loadtxt(data_root / "uk_data.csv", delimiter=",")
    yearlab = _read_string_csv(data_root / "yearlab.csv")
    names_x = _read_string_csv(data_root / "names_x.csv")
    names_x11 = _read_string_csv(data_root / "names_x11.csv")
    prices = np.loadtxt(data_root / "prices.csv", delimiter=",")
    return MatlabDataset(
        uk_data=np.asarray(uk_data, dtype=float),
        yearlab=yearlab,
        names_x=names_x,
        names_x11=names_x11,
        prices=np.asarray(prices, dtype=float).reshape(-1),
    )


def load_names_y(data_root: Path = CSV_DATA_ROOT) -> list[str]:
    """Load the benchmark target-variable names from CSV."""

    return _read_string_csv(data_root / "names_y.csv")
