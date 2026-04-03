from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..paths import MATLAB_ROOT


@dataclass(frozen=True)
class AjrDataset:
    data: np.ndarray


@dataclass(frozen=True)
class LevittDataset:
    data: np.ndarray


@dataclass(frozen=True)
class EminentDomainDataset:
    panel: np.ndarray
    probabilities: np.ndarray


def _load_delimited(path: Path, delimiter: str) -> np.ndarray:
    return np.genfromtxt(path, delimiter=delimiter, names=True, dtype=float, encoding="utf-8")


def load_ajr_dataset() -> AjrDataset:
    path = MATLAB_ROOT / "Institutions" / "acemoglu_col_notext.txt"
    return AjrDataset(data=_load_delimited(path, "\t"))


def load_levitt_dataset() -> LevittDataset:
    path = MATLAB_ROOT / "Abortion" / "levitt_ex.dat"
    return LevittDataset(data=_load_delimited(path, "\t"))


def load_eminent_domain_dataset() -> EminentDomainDataset:
    panel_path = MATLAB_ROOT / "EminentDomain" / "temp_CSHomePrice.mat.csv"
    probs_path = MATLAB_ROOT / "EminentDomain" / "probs.txt"
    return EminentDomainDataset(
        panel=_load_delimited(panel_path, ","),
        probabilities=_load_delimited(probs_path, "\t"),
    )


def write_matrix_csv(path: Path, headers: list[str], matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(np.asarray(matrix, dtype=float))
