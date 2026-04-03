from __future__ import annotations

from statistics import NormalDist

import mpmath as mp
import numpy as np


def normal_ppf(probability: float) -> float:
    return float(NormalDist().inv_cdf(probability))


def student_t_cdf(value: float, degrees_of_freedom: int) -> float:
    x = float(value)
    nu = float(degrees_of_freedom)
    if x == 0.0:
        return 0.5

    z = nu / (nu + x * x)
    ibeta = mp.betainc(nu / 2.0, 0.5, 0, z, regularized=True)
    if x > 0:
        return float(1 - 0.5 * ibeta)
    return float(0.5 * ibeta)


def student_t_ppf(probability: float, degrees_of_freedom: int) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie in (0, 1)")

    if probability == 0.5:
        return 0.0

    if probability < 0.5:
        return -student_t_ppf(1.0 - probability, degrees_of_freedom)

    lower = 0.0
    upper = 1.0
    while student_t_cdf(upper, degrees_of_freedom) < probability:
        upper *= 2.0

    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        if student_t_cdf(midpoint, degrees_of_freedom) < probability:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def quantile(values: np.ndarray, probability: float) -> float:
    flattened = np.asarray(values, dtype=float).ravel()
    return float(np.quantile(flattened, probability))
