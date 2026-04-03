"""Dataset loading and panel selection for the original FRED-MD workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bvar.config import FredMDDataConfig
from bvar.interfaces import DatasetLoader, LoadedDataset
from bvar.transforms import fred_transform


class PanelSize:
    """Named panel subsets carried over from the MATLAB project."""

    SMALL = [32, 98, 71]
    MEDIUM = SMALL + [119, 24, 126, 77]
    LARGE = MEDIUM + [1, 2, 3, 4, 5, 66, 65, 72, 91, 89, 88, 90, 63]
    XLARGE = LARGE + [57, 58, 59, 118, 69, 67, 68, 70, 78, 79, 73, 74, 75, 76, 20, 21, 22, 45, 96, 6]
    HUGE = XLARGE + [7, 8, 9, 10, 11, 12, 19, 23, 25, 31, 33, 34, 35, 36, 46, 47, 48, 53, 54, 55, 56, 64, 80, 81, 82, 83, 84, 85, 86, 87, 92, 93, 94, 95, 97, 99, 116, 117, 126, 127]
    GIGANTIC = XLARGE + [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 23, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 64, 80, 81, 82, 83, 84, 85, 86, 87, 92, 93, 94, 95, 97, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 120, 121, 122, 123, 124, 125, 127]

    @classmethod
    def resolve(cls, name: str) -> list[int]:
        """Resolve a named panel size into 1-based column indices."""

        if not hasattr(cls, name.upper()):
            raise ValueError(f"Unknown panel size: {name}")
        return list(getattr(cls, name.upper()))


@dataclass(frozen=True)
class FredMDLoader(DatasetLoader):
    """Load and transform the original FRED-MD workbook used by the MATLAB code."""

    config: FredMDDataConfig

    def load(self) -> LoadedDataset:
        """Read the workbook, apply transformations, and return the selected panel."""

        workbook_path = Path(self.config.workbook_path)
        raw = pd.read_excel(workbook_path, sheet_name=self.config.sheet_name, header=None)

        series_names = raw.iloc[0, 1:].astype(str).tolist()
        transform_codes = pd.to_numeric(raw.iloc[1, 1:], errors="coerce").to_numpy(dtype=int)
        dates = pd.to_datetime(raw.iloc[2:, 0], errors="coerce")
        data = raw.iloc[2:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

        transformed = np.column_stack(
            [
                fred_transform(data[:, column], int(transform_codes[column]), self.config.scale_log_differences_by_100)
                for column in range(data.shape[1])
            ]
        )

        panel_indices = np.array(PanelSize.resolve(self.config.panel_size), dtype=int) - 1
        transformed = transformed[2:, :][:, panel_indices]
        selected_names = [series_names[idx] for idx in panel_indices]
        selected_codes = transform_codes[panel_indices]
        selected_dates = pd.DatetimeIndex(dates.iloc[2:])

        return LoadedDataset(
            values=transformed,
            series_names=selected_names,
            dates=selected_dates,
            transform_codes=selected_codes,
        )


@dataclass(frozen=True)
class NumericTextLoader(DatasetLoader):
    """Load whitespace- or delimiter-separated numeric matrices from text files."""

    path: Path
    delimiter: str | None = None
    start_date: str = "1970-01-01"
    frequency: str = "Q"
    prefix: str = "series"

    def load(self) -> LoadedDataset:
        """Load a numeric matrix and synthesize metadata suitable for experiments."""

        values = np.loadtxt(self.path, delimiter=self.delimiter)
        n_obs, n_series = values.shape
        dates = pd.date_range(start=self.start_date, periods=n_obs, freq=self.frequency)
        names = [f"{self.prefix}_{idx + 1}" for idx in range(n_series)]
        return LoadedDataset(
            values=values,
            series_names=names,
            dates=pd.DatetimeIndex(dates),
            transform_codes=np.ones(n_series, dtype=int),
        )
