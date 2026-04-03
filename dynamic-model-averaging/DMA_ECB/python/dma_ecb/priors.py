from __future__ import annotations

"""Prior construction for the dynamic regression coefficients and model weights."""

from dataclasses import dataclass

import numpy as np

from .config import DMAConfig
from .types import ModelSpace, PreparedData


@dataclass(frozen=True)
class PriorState:
    """Initial state required by the recursive DMA filter."""

    theta_0_prmean: list[np.ndarray]
    theta_0_prvar: list[np.ndarray]
    v_0: float
    prob_0_prmean: float
    inv_lambda: float
    expert_weight: float
    t0: int


def build_priors(config: DMAConfig, data: PreparedData, model_space: ModelSpace) -> PriorState:
    """Construct coefficient priors, initial variance, and model-weight priors."""

    t0 = data.yearlab.index(config.first_sample_ends)
    theta_0_prmean: list[np.ndarray] = []
    theta_0_prvar: list[np.ndarray] = []

    for restricted in model_space.index_z_t:
        dim = data.z_unrestricted.shape[1] + len(restricted)
        if config.prior_theta == 1:
            theta_0_prmean.append(np.zeros(dim, dtype=float))
            theta_0_prvar.append(4 * np.eye(dim, dtype=float))
            continue

        restricted_part = data.z_t[: t0 + 1, list(restricted)] if restricted else np.zeros((t0 + 1, 0))
        x_t = np.column_stack((data.z_unrestricted[: t0 + 1, :], restricted_part)) if data.z_unrestricted.size else restricted_part
        varx = np.var(x_t, axis=0)
        varx[varx == 0] = 0.01
        vary = np.var(data.y_t[: t0 + 1])
        theta_0_prmean.append(np.zeros(dim, dtype=float))
        theta_0_prvar.append(2 * np.diag(vary / varx))

    v_0 = 1e-3 if config.initial_v_0 == 1 else float(np.var(data.y_t[: t0 + 1]) / 4)
    prob_0_prmean = 1 / model_space.k
    expert_weight = 1 / model_space.k if config.expert_opinion == 1 else 0.0
    if expert_weight == 0 and config.forgetting_method == 2:
        expert_weight = 1.0

    return PriorState(
        theta_0_prmean=theta_0_prmean,
        theta_0_prvar=theta_0_prvar,
        v_0=v_0,
        prob_0_prmean=prob_0_prmean,
        inv_lambda=1 / config.lambda_,
        expert_weight=expert_weight,
        t0=t0,
    )
