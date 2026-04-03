from __future__ import annotations

"""File-loading helpers for the preserved ECB dataset.

The Python port intentionally reads the `.dat` files shipped with the
original MATLAB example so the numerical workflow stays tied to the
legacy source data.
"""

from pathlib import Path

import numpy as np

from .types import RawData


def _load_vector(path: Path) -> np.ndarray:
    return np.loadtxt(path, ndmin=1)


def _load_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_raw_data(data_dir: Path) -> RawData:
    """Load all raw series, metadata, and labels from `data_dir`."""

    return RawData(
        hicp_sa=_load_vector(data_dir / "HICP_SA.dat"),
        xdata=np.loadtxt(data_dir / "xdata.dat"),
        otherdata=np.loadtxt(data_dir / "otherdata.dat"),
        tcode1=_load_vector(data_dir / "tcode1.dat").astype(int),
        tcode2=_load_vector(data_dir / "tcode2.dat").astype(int),
        tcode_other=_load_vector(data_dir / "tcode_other.dat").astype(int),
        sample_begin=_load_vector(data_dir / "sample_begin.dat").astype(int),
        sample_begin_other=_load_vector(data_dir / "sample_begin_other.dat").astype(int),
        names_x=_load_names(data_dir / "namesX.dat"),
        names_other=_load_names(data_dir / "namesOTHER.dat"),
        yearlab=_load_names(data_dir / "yearlab.dat"),
    )
