from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stats import student_t_ppf


@dataclass(frozen=True)
class CrossValidationSummary:
    lambda_value: float
    mean_loss: np.ndarray
    std_loss: np.ndarray


def one_standard_error_rule(
    losses: np.ndarray,
    lambda_grid: np.ndarray,
    *,
    fold_count: int,
) -> CrossValidationSummary:
    mean_loss = losses.mean(axis=1)
    std_loss = losses.std(axis=1, ddof=0)
    min_mask = mean_loss == mean_loss.min()
    critical_value = student_t_ppf(1.0 - 0.16, fold_count - 1)
    bound = float(np.max(mean_loss[min_mask] + critical_value * std_loss[min_mask]))
    admissible = lambda_grid[mean_loss < bound]
    lambda_value = float(np.sqrt(fold_count / (fold_count - 1)) * np.max(admissible))
    return CrossValidationSummary(lambda_value=lambda_value, mean_loss=mean_loss, std_loss=std_loss)
