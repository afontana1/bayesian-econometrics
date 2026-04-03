from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RawData:
    hicp_sa: np.ndarray
    xdata: np.ndarray
    otherdata: np.ndarray
    tcode1: np.ndarray
    tcode2: np.ndarray
    tcode_other: np.ndarray
    sample_begin: np.ndarray
    sample_begin_other: np.ndarray
    names_x: list[str]
    names_other: list[str]
    yearlab: list[str]


@dataclass(frozen=True)
class PreparedData:
    y_t: np.ndarray
    z_t: np.ndarray
    z_unrestricted: np.ndarray
    yearlab: list[str]
    xnames: list[str]
    t: int
    m: int
    h: int


@dataclass(frozen=True)
class ModelSpace:
    k: int
    index_z_t: list[tuple[int, ...]]
    index: list[tuple[int, ...]]
