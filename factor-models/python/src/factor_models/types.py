"""Shared dataclasses used across the library."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

Array = np.ndarray


@dataclass(slots=True)
class FAVARDataSet:
    """Container for the Bernanke-Boivin-Eliasz style FAVAR dataset."""

    xdata: Array
    ydata: Array
    transformation_codes: Array
    slow_codes: Array
    year_labels: Array
    x_names: list[str]
    source_dir: Path
