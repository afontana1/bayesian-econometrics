from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationMetrics:
    sigma2_mean: float
    prediction_error: float
    false_negative: int
    false_positive: int
    true_positive: int
    bias_signal: float
    mse_signal: float
    bias_all: float
    mse_all: float
    bias_noise: float
    mse_noise: float


def compute_metrics(
    x: np.ndarray,
    beta_draws: np.ndarray,
    sigma2_draws: np.ndarray,
    beta_true: np.ndarray,
    selected_beta: np.ndarray,
) -> SimulationMetrics:
    posterior_mean = beta_draws.mean(axis=0)
    signal_slice = slice(0, 6)
    noise_slice = slice(6, None)

    return SimulationMetrics(
        sigma2_mean=float(sigma2_draws.mean()),
        prediction_error=float(np.linalg.norm(x @ posterior_mean - x @ beta_true)),
        false_negative=int(np.sum((selected_beta == 0.0) & (beta_true != 0.0))),
        false_positive=int(np.sum((selected_beta != 0.0) & (beta_true == 0.0))),
        true_positive=int(np.sum((selected_beta != 0.0) & (beta_true != 0.0))),
        bias_signal=float(np.mean(np.abs(posterior_mean[signal_slice] - beta_true[signal_slice]))),
        mse_signal=float(np.mean((posterior_mean[signal_slice] - beta_true[signal_slice]) ** 2)),
        bias_all=float(np.mean(np.abs(posterior_mean - beta_true))),
        mse_all=float(np.mean((posterior_mean - beta_true) ** 2)),
        bias_noise=float(np.mean(np.abs(posterior_mean[noise_slice] - beta_true[noise_slice]))),
        mse_noise=float(np.mean((posterior_mean[noise_slice] - beta_true[noise_slice]) ** 2)),
    )
