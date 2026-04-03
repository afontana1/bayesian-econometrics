"""Posterior result objects returned by the SSVS VAR sampler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SSVSResult:
    """Structured posterior output from the Gibbs sampler."""

    coefficient_draws: np.ndarray
    covariance_diag_draws: np.ndarray
    gamma_draws: np.ndarray
    omega_draws: np.ndarray
    psi_matrix_draws: np.ndarray
    coefficient_matrix_draws: np.ndarray
    posterior_mean_coefficients: np.ndarray
    posterior_mean_psi: np.ndarray
    gamma_probabilities: np.ndarray
    omega_probabilities: np.ndarray
    regressor_labels: tuple[str, ...]

    def coefficient_summary(self) -> dict[str, np.ndarray]:
        """Return mean and median summaries for the coefficient matrix draws."""

        return {
            "mean": self.posterior_mean_coefficients,
            "median": np.median(self.coefficient_matrix_draws, axis=2),
        }

    def covariance_summary(self) -> dict[str, np.ndarray]:
        """Return posterior summaries for the triangular covariance factor."""

        return {
            "mean": self.posterior_mean_psi,
            "median": np.median(self.psi_matrix_draws, axis=2),
        }
