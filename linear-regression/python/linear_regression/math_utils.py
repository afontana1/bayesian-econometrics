from __future__ import annotations

import math

import numpy as np


def normal_pdf(x: np.ndarray, mean: float | np.ndarray, std: float | np.ndarray) -> np.ndarray:
    std = np.asarray(std)
    variance = std**2
    return np.exp(-0.5 * ((x - mean) ** 2) / variance) / np.sqrt(2.0 * np.pi * variance)


def log_normal_pdf(x: float, mean: float, std: float) -> float:
    variance = std**2
    return -0.5 * math.log(2.0 * math.pi * variance) - ((x - mean) ** 2) / (2.0 * variance)


def student_t_pdf(x: float, df: float) -> float:
    numerator = math.gamma((df + 1.0) / 2.0)
    denominator = math.sqrt(df * math.pi) * math.gamma(df / 2.0)
    return numerator / denominator * (1.0 + (x**2) / df) ** (-(df + 1.0) / 2.0)


def safe_clip_probabilities(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.clip(values, eps, 1.0 - eps)
