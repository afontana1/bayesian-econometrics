from __future__ import annotations

"""Single-model time-varying-parameter regression.

This is the direct Python translation of the simpler MATLAB demonstration
that removes model averaging and keeps only one recursive TVP regression.
"""

from dataclasses import dataclass

import numpy as np

from .config import SingleModelConfig
from .preprocessing import prepare_data
from .validation import validate_single_model_config


@dataclass(frozen=True)
class SingleModelResults:
    """Outputs from the one-model recursive filter."""

    y_t: np.ndarray
    yearlab: list[str]
    xnames: list[str]
    theta_pred: np.ndarray
    theta_update: np.ndarray
    y_t_pred: np.ndarray
    e_t: np.ndarray
    v_t: np.ndarray


def run_single_model(config: SingleModelConfig | None = None) -> SingleModelResults:
    """Run the single-model TVP example."""

    config = config or SingleModelConfig()
    validate_single_model_config(config)

    data = prepare_data(config, apply_dma=1)
    x_t = np.column_stack((data.z_unrestricted, data.z_t)) if data.z_unrestricted.size else data.z_t

    theta_0_prmean = np.zeros(data.m, dtype=float)
    theta_0_prvar = 10 * np.eye(data.m, dtype=float)
    v_0 = float(np.var(data.y_t[: data.t]) / 4)

    theta_pred = np.zeros((data.m, data.t), dtype=float)
    theta_update = np.zeros((data.m, data.t), dtype=float)
    r_t = np.zeros((data.m, data.m, data.t), dtype=float)
    s_t = np.zeros((data.m, data.m, data.t), dtype=float)
    y_t_pred = np.zeros(data.t, dtype=float)
    e_t = np.zeros(data.t, dtype=float)
    v_t = np.zeros(data.t, dtype=float)

    for irep in range(data.t):
        # State prediction.
        if irep == 0:
            theta_pred[:, irep] = theta_0_prmean
            r_t[:, :, irep] = (1 / config.lambda_) * theta_0_prvar
        else:
            theta_pred[:, irep] = theta_update[:, irep - 1]
            r_t[:, :, irep] = (1 / config.lambda_) * s_t[:, :, irep - 1]

        y_t_pred[irep] = float(x_t[irep, :] @ theta_pred[:, irep])
        e_t[irep] = float(data.y_t[irep] - x_t[irep, :] @ theta_pred[:, irep])

        # Recursive measurement-variance update.
        if irep < 1:
            a_t = (e_t[irep] ** 2) - float(x_t[irep, :] @ r_t[:, :, irep] @ x_t[irep, :].T)
            v_t[irep] = a_t if a_t > 0 else v_0
        else:
            a_t = e_t[irep - 1] ** 2
            v_t[irep] = config.kappa * v_t[irep - 1] + (1 - config.kappa) * a_t
            if v_t[irep] <= 0:
                v_t[irep] = v_t[irep - 1]

        # Kalman-style coefficient update.
        inv_term = 1 / (v_t[irep] + float(x_t[irep, :] @ r_t[:, :, irep] @ x_t[irep, :].T))
        rx = r_t[:, :, irep] @ x_t[irep, :].T
        theta_update[:, irep] = theta_pred[:, irep] + rx * inv_term * e_t[irep]
        s_t[:, :, irep] = r_t[:, :, irep] - np.outer(rx, x_t[irep, :] @ r_t[:, :, irep]) * inv_term

    return SingleModelResults(
        y_t=data.y_t[: data.t],
        yearlab=data.yearlab,
        xnames=data.xnames,
        theta_pred=theta_pred,
        theta_update=theta_update,
        y_t_pred=y_t_pred,
        e_t=e_t,
        v_t=v_t,
    )
