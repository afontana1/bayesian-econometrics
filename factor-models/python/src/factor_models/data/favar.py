"""Data loading helpers for the original FAVAR dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from factor_models.types import FAVARDataSet


def _read_name_file(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_favar_dataset(source_dir: str | Path) -> FAVARDataSet:
    """Load the original FAVAR input files from disk."""

    base = Path(source_dir).resolve()
    return FAVARDataSet(
        xdata=np.loadtxt(base / "xdata.dat"),
        ydata=np.loadtxt(base / "ydata.dat"),
        transformation_codes=np.loadtxt(base / "tcode.dat", dtype=int),
        slow_codes=np.loadtxt(base / "slowcode.dat", dtype=int),
        year_labels=np.loadtxt(base / "yearlab.dat"),
        x_names=_read_name_file(base / "namesX.dat"),
        source_dir=base,
    )
