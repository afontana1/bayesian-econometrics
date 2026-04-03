from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ExcelMacroDataLoader:
    """Loads macroeconomic data from Excel sheets used by the MATLAB package."""

    path: Path
    sheet_name: str = "Data"

    def load_raw(self):
        import pandas as pd

        return pd.read_excel(self.path, sheet_name=self.sheet_name)

    def load_numeric_panel(self):
        frame = self.load_raw()
        numeric = frame.select_dtypes(include=["number"]).copy()
        numeric.index = frame.index
        return numeric
