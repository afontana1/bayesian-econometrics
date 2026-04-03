from __future__ import annotations

"""Dynamic Model Averaging implementation.

This module reproduces the recursive filtering logic from `DMA_ECB.m`:
each candidate model has time-varying regression coefficients updated by a
Kalman-style recursion, while model probabilities evolve according to
their predictive likelihood and the chosen forgetting scheme.
"""

from dataclasses import dataclass

import numpy as np

from .config import DMAConfig
from .model_space import build_model_space
from .preprocessing import prepare_data
from .priors import build_priors
from .stats import ForecastStats, compute_forecast_stats
from .validation import validate_dma_config


@dataclass(frozen=True)
class DMAResults:
    """Outputs from a full DMA run.

    The arrays are intentionally exposed rather than hidden behind methods
    so users can inspect model probabilities, forecasts, and diagnostics
    exactly as they would in the MATLAB workspace.
    """

    y_t: np.ndarray
    yearlab: list[str]
    xnames: list[str]
    prob_pred: np.ndarray
    prob_update: np.ndarray
    y_t_dma: np.ndarray
    var_dma: np.ndarray
    y_t_best: np.ndarray
    var_best: np.ndarray
    log_pl_dma: np.ndarray
    log_pl_best: np.ndarray
    max_prob: np.ndarray
    best_model: np.ndarray
    dma_stats: ForecastStats
    dms_stats: ForecastStats
    model_index: list[tuple[int, ...]]
    restricted_model_index: list[tuple[int, ...]]


def run_dma(config: DMAConfig | None = None) -> DMAResults:
    """Run the full Dynamic Model Averaging forecast exercise."""

    config = config or DMAConfig()
    validate_dma_config(config)

    data = prepare_data(config, apply_dma=config.apply_dma)
    model_space = build_model_space(data, apply_dma=config.apply_dma, intercept=config.intercept, plag=config.plag)
    priors = build_priors(config, data, model_space)

    theta_pred: list[np.ndarray | None] = [None] * model_space.k
    r_t: list[np.ndarray | None] = [None] * model_space.k
    prob_pred = np.zeros((data.t, model_space.k), dtype=float)
    y_t_pred: list[np.ndarray] = [np.zeros(data.t, dtype=float) for _ in range(model_space.k)]
    y_t_pred_h: list[np.ndarray] = [np.zeros(data.t, dtype=float) for _ in range(model_space.k)]
    e_t: list[np.ndarray] = [np.zeros(data.t, dtype=float) for _ in range(model_space.k)]
    v_t: list[np.ndarray] = [np.zeros(data.t, dtype=float) for _ in range(model_space.k)]
    theta_update: list[np.ndarray | None] = [None] * model_space.k
    s_t: list[np.ndarray | None] = [None] * model_space.k
    variance: list[np.ndarray] = [np.zeros(data.t, dtype=float) for _ in range(model_space.k)]
    w_t: list[np.ndarray] = [np.zeros(data.t, dtype=float) for _ in range(model_space.k)]
    prob_update = np.zeros((data.t, model_space.k), dtype=float)
    y_t_dma = np.zeros(data.t, dtype=float)
    var_dma = np.zeros(data.t, dtype=float)
    y_t_best = np.zeros(data.t, dtype=float)
    var_best = np.zeros(data.t, dtype=float)
    log_pl_dma = np.zeros(data.t, dtype=float)
    log_pl_best = np.zeros(data.t, dtype=float)
    offset = 1e-20

    for irep in range(data.t):
        # Step 1: evolve last period's model probabilities using the chosen
        # forgetting rule before seeing the current observation.
        if irep > 0:
            if config.forgetting_method == 1:
                sum_prob = np.sum(config.alpha * prob_update[irep - 1, :] + (1 - config.alpha) * priors.expert_weight)
            else:
                sum_prob_a = np.sum((prob_update[irep - 1, :] ** config.alpha) * (priors.expert_weight ** (1 - config.alpha)))

        log_pl = np.zeros(model_space.k, dtype=float)
        for k, restricted in enumerate(model_space.index_z_t):
            restricted_part = data.z_t[:, list(restricted)] if restricted else np.zeros((data.z_t.shape[0], 0))
            x_t = np.column_stack((data.z_unrestricted, restricted_part)) if data.z_unrestricted.size else restricted_part

            # Step 2: predict the state for model k.
            if irep == 0:
                theta_pred[k] = priors.theta_0_prmean[k].copy()
                r_t[k] = priors.inv_lambda * priors.theta_0_prvar[k]
                temp1 = priors.prob_0_prmean**config.alpha
                prob_pred[irep, k] = temp1 / (model_space.k * temp1)
            else:
                theta_pred[k] = theta_update[k].copy()
                r_t[k] = priors.inv_lambda * s_t[k]
                if config.forgetting_method == 1:
                    prob_pred[irep, k] = (config.alpha * prob_update[irep - 1, k] + (1 - config.alpha) * priors.expert_weight) / sum_prob
                else:
                    numerator = (prob_update[irep - 1, k] ** config.alpha) * (priors.expert_weight ** (1 - config.alpha)) + offset
                    prob_pred[irep, k] = numerator / (sum_prob_a + offset)

            # Step 3: form one-step and h-step predictions using the current
            # coefficient estimate.
            y_t_pred[k][irep] = float(x_t[irep, :] @ theta_pred[k])
            y_t_pred_h[k][irep] = float(x_t[irep + config.h_fore, :] @ theta_pred[k])
            e_t[k][irep] = float(data.y_t[irep] - y_t_pred[k][irep])

            r_mat = r_t[k]
            x_rx = float(x_t[irep, :] @ r_mat @ x_t[irep, :].T)

            if irep == 0:
                v_t[k][irep] = priors.v_0
            else:
                a_t = e_t[k][irep - 1] ** 2
                v_t[k][irep] = config.kappa * v_t[k][irep - 1] + (1 - config.kappa) * a_t

            # Step 4: Kalman-style coefficient update for model k.
            rx = r_mat @ x_t[irep, :].T
            kv = v_t[k][irep] + x_rx
            kg = rx / kv
            theta_update[k] = theta_pred[k] + kg * e_t[k][irep]
            s_t[k] = r_mat - np.outer(kg, x_t[irep, :] @ r_mat)

            # Step 5: evaluate the predictive likelihood, which becomes the
            # Bayes-style updating signal for the model weight.
            variance[k][irep] = v_t[k][irep] + x_rx
            if variance[k][irep] <= 0:
                variance[k][irep] = abs(variance[k][irep])

            mean = float(x_t[irep, :] @ theta_pred[k])
            f_l = (1 / np.sqrt(2 * np.pi * variance[k][irep])) * np.exp(-0.5 * (((data.y_t[irep] - mean) ** 2) / variance[k][irep]))
            w_t[k][irep] = prob_pred[irep, k] * f_l
            log_pl[k] = np.log(f_l + offset)

        # Normalize model weights to obtain posterior model probabilities.
        sum_w_t = float(sum(w[irep] for w in w_t))
        for k in range(model_space.k):
            prob_update[irep, k] = (w_t[k][irep] + offset) / (sum_w_t + offset)

        # Aggregate forecasts across models using predicted probabilities.
        for k in range(model_space.k):
            model_i_weight = prob_pred[irep, k]
            y_t_dma[irep] += y_t_pred_h[k][irep] * model_i_weight
            var_dma[irep] += variance[k][irep] * model_i_weight
            log_pl_dma[irep] += log_pl[k] * model_i_weight

        temp_best_model = int(np.argmax(prob_update[irep, :]))
        log_pl_best[irep] = log_pl[temp_best_model]

    max_prob = np.max(prob_pred, axis=1)
    best_model = np.argmax(prob_pred, axis=1)
    # Dynamic model selection chooses the single most probable model each period.
    for ii in range(data.t):
        y_t_best[ii] = y_t_pred_h[best_model[ii]][ii]
        var_best[ii] = variance[best_model[ii]][ii]

    y_eval = data.y_t[: data.t]
    dma_stats = compute_forecast_stats(y_eval, y_t_dma, config.h_fore, priors.t0)
    dms_stats = compute_forecast_stats(y_eval, y_t_best, config.h_fore, priors.t0)

    return DMAResults(
        y_t=y_eval,
        yearlab=data.yearlab,
        xnames=data.xnames,
        prob_pred=prob_pred,
        prob_update=prob_update,
        y_t_dma=y_t_dma,
        var_dma=var_dma,
        y_t_best=y_t_best,
        var_best=var_best,
        log_pl_dma=log_pl_dma,
        log_pl_best=log_pl_best,
        max_prob=max_prob,
        best_model=best_model,
        dma_stats=dma_stats,
        dms_stats=dms_stats,
        model_index=model_space.index,
        restricted_model_index=model_space.index_z_t,
    )
