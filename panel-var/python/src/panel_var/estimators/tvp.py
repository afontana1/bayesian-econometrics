from __future__ import annotations

"""Time-varying parameter panel-VAR filtering primitives."""

from dataclasses import dataclass

import numpy as np

from ..core.linear_algebra import mvn_pdf, stable_inverse, symmetric


@dataclass(slots=True)
class TVPStateResult:
    """Smoothed state path and covariance path returned by the Kalman routine."""

    theta_smoothed: np.ndarray
    sigma_smoothed: np.ndarray
    predictive_likelihood: float


class PVARKalmanFilter:
    """Kalman filter and smoother for structured TVP panel VARs.

    This class exposes the reusable core of the large-model MATLAB scripts.
    It estimates latent coefficient states and time-varying covariance
    matrices under forgetting-factor dynamics.
    """

    def fit(
        self,
        y_t: np.ndarray,
        x_t: np.ndarray,
        n_cross_sections: int,
        n_variables_per_section: int,
        dimension: int,
        periods: int,
        ksi_all: np.ndarray,
        sigma_canova: float,
        lambda_factor: float,
        kappa: float,
    ) -> TVPStateResult:
        """Run the forward filter and backward smoother for a TVP panel VAR."""
        n_0 = dimension + 2
        v_0 = 4.0 * np.eye(dimension)
        k_state = ksi_all.shape[1]
        theta_pred = np.zeros((k_state, periods))
        theta_update = np.zeros((k_state, periods))
        e_t = np.zeros((dimension, periods))
        v_t = np.zeros((dimension, dimension, periods))
        n_t = np.zeros(periods)
        sigma_t = np.zeros((dimension, dimension, periods))
        s_t = np.zeros((k_state, k_state))

        for irep in range(periods):
            if irep == 0:
                theta_pred[:, irep] = 0.0
                r_t = 10.0 * np.eye(k_state)
            else:
                theta_pred[:, irep] = theta_update[:, irep - 1]
                r_t = s_t + np.diag(np.diag(((1 - lambda_factor) / lambda_factor) * s_t))

            xksi = x_t[irep * dimension : (irep + 1) * dimension, :] @ ksi_all
            y_pred = xksi @ theta_pred[:, irep]
            e_t[:, irep] = y_t[irep, :] - y_pred
            xt = x_t[irep * dimension : (irep + 1) * dimension, :]
            scale = np.eye(n_cross_sections * n_variables_per_section) + sigma_canova * xt @ xt.T
            e2_t = stable_inverse(scale) @ np.outer(e_t[:, irep], e_t[:, irep])

            if irep == 0:
                n_t[irep] = n_0 + 1
                a_t = 1 / n_t[irep]
                v_t[:, :, irep] = (1 - a_t) * v_0 + a_t * e2_t
            else:
                n_t[irep] = kappa * n_t[irep - 1] + 1
                v_t[:, :, irep] = kappa * v_t[:, :, irep - 1] + e2_t / (xksi @ r_t @ xksi.T + np.eye(dimension))
            sigma_t[:, :, irep] = symmetric(v_t[:, :, irep]) / (n_t[irep] - dimension - 1)

            rx = r_t @ xksi.T
            kv = scale @ sigma_t[:, :, irep] + xksi @ rx
            kg = rx @ stable_inverse(kv)
            theta_update[:, irep] = theta_pred[:, irep] + kg @ e_t[:, irep]
            s_t = r_t - kg @ (xksi @ r_t)

        theta_new = np.zeros_like(theta_update)
        theta_new[:, -1] = theta_update[:, -1]
        sigma_new = np.zeros_like(sigma_t)
        sigma_new[:, :, -1] = sigma_t[:, :, -1]
        v_t_new = np.zeros_like(v_t)
        v_t_new[:, :, -1] = v_t[:, :, -1]
        n_t_new = np.zeros_like(n_t)
        n_t_new[-1] = n_t[-1]

        for irep in range(periods - 2, -1, -1):
            theta_new[:, irep] = theta_update[:, irep] + lambda_factor * (theta_new[:, irep + 1] - theta_pred[:, irep + 1])
            n_t_new[irep] = (1 - kappa) * n_t[irep] + kappa * n_t_new[irep + 1]
            v_t_new[:, :, irep] = (1 - kappa) * v_t[:, :, irep] + kappa * v_t_new[:, :, irep + 1]
            sigma_new[:, :, irep] = symmetric(v_t_new[:, :, irep]) / (n_t_new[irep] - dimension - 1)

        predictive_likelihood = mvn_pdf(e_t[:, -1], np.zeros(dimension), kv)
        return TVPStateResult(theta_smoothed=theta_new, sigma_smoothed=sigma_new, predictive_likelihood=predictive_likelihood)
