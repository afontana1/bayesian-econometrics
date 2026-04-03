"""Dynamic model averaging workflows.

This module ports the three top-level MATLAB DMA scripts:

- ``DMA_lag.m`` via ``root_dma_config``
- ``DMA_lag11.m`` via ``dma11_config``
- ``DMA_lag_train.m`` via ``train_dma_config``

The implementation keeps the original algorithmic structure:
build factor blocks, enumerate model combinations, run a recursive
state-space update for each candidate model, then combine model-level
forecasts using time-varying probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .data import load_root_dataset
from .stats import ForecastSummary
from .transforms import extract_factors, mlag2, yfcsta


ROOT_BLOCKS = {
    "int": [19, 20, 21, 22, 23, 24, 25, 26, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
    "out": [2, 3, 4, 5, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84],
    "price": [6, 30, 31, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132],
    "demand": [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 50, 51, 52, 53, 54, 55, 56, 57, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 133, 134, 135],
    "fin": [27, 28, 29, 42, 43, 44, 45, 46, 47, 48, 49, 96, 136, 137, 138, 139, 140],
    "house": [58, 59, 60],
    "money": [61, 62, 63, 64, 65, 66, 67],
    "labour": [97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115],
}

ELEVEN_BLOCKS = {
    "int": [19, 20, 21, 22, 23, 24, 25, 26, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
    "out": [2, 3, 4, 5, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84],
    "price": [6, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132],
    "cost": [30, 31, 99, 100],
    "demand": [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 50, 51, 52, 53, 54, 55, 56, 57, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 133, 134, 135],
    "finst": [27, 28, 29],
    "finex": [42, 43, 44, 45],
    "finr": [46, 47, 48, 49, 96, 136, 137, 138, 139, 140],
    "house": [58, 59, 60],
    "money": [61, 62, 63, 64, 65, 66, 67],
    "labour": [97, 98, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115],
}


@dataclass(slots=True)
class DMAConfig:
    """Configuration for a DMA run.

    Attributes mirror the script-level parameters in the MATLAB code:
    forecast horizon, dependent variable selection, estimation start date,
    lag structure, and forgetting/prior settings.
    """

    horizon: int
    dep_var: int | None
    date: str
    plag: int
    hlag: int
    prior_mean: float = 0.0
    prior_var: float = 100.0
    lamda: float = 1.0
    alpha: float = 1.0
    block_variant: str = "root"
    price_target_column: int | None = None


@dataclass(slots=True)
class DMAResult:
    """Container for a completed DMA run."""

    yearlab: list[str]
    y_actual: np.ndarray
    y_dma: np.ndarray
    y_best: np.ndarray
    best_model: np.ndarray
    max_prob: np.ndarray
    prob_update: np.ndarray
    pfact: np.ndarray
    expected_size: np.ndarray
    model_indices: list[np.ndarray]
    predictor_names: list[str]
    summary: ForecastSummary


def _matlab_indices(indices: list[int]) -> np.ndarray:
    return np.asarray(indices, dtype=int) - 1


def _standardize(xraw: np.ndarray) -> np.ndarray:
    std = np.std(xraw, axis=0, ddof=0)
    std[std == 0.0] = 1.0
    return xraw / std


def _build_factor_matrix(xraw: np.ndarray, t0: int, blocks: dict[str, list[int]]) -> tuple[np.ndarray, list[str]]:
    factors = []
    names = []
    for name, block in blocks.items():
        factor, _ = extract_factors(xraw[:t0, :][:, _matlab_indices(block)], 1)
        factors.append(factor)
        names.append(name)
    return np.hstack(factors), names


def _all_model_indices(n_blocks: int, plag: int, hlag: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    index_temp: list[np.ndarray] = []
    for choose in range(1, n_blocks + 1):
        for combo in combinations(range(n_blocks), choose):
            picks = list(combo)
            full = picks.copy()
            for lag in range(1, hlag + 1):
                full.extend([pick + lag * n_blocks for pick in picks])
            index_temp.append(np.asarray(full, dtype=int))
    index_temp.append(np.asarray([], dtype=int))
    index = []
    for item in index_temp:
        index.append(np.concatenate([np.arange(plag + 1), item + plag + 1]))
    return index_temp, index


def _predictor_names(base_names: list[str], plag: int, hlag: int) -> list[str]:
    names = ["constant"]
    names.extend([f"ARY_{ii}" for ii in range(1, plag + 1)])
    for lag in range(1, hlag + 2):
        for name in base_names:
            names.append(f"{name}_{lag}")
    return names


def run_dma(config: DMAConfig) -> DMAResult:
    """Run the DMA recursion for one configuration.

    The function loads the legacy MATLAB data files, reconstructs the
    factor blocks, generates the full model list, and then executes the
    recursive DMA update over the evaluation sample.
    """

    dataset = load_root_dataset()
    xraw = _standardize(dataset.uk_data.copy())
    blocks = ROOT_BLOCKS if config.block_variant in {"root", "train"} else ELEVEN_BLOCKS
    names_x = dataset.names_x if config.block_variant in {"root", "train"} else dataset.names_x11

    if config.price_target_column is not None:
        y_source = dataset.prices[:, config.price_target_column]
        y2 = y_source[1 : y_source.shape[0] - config.horizon + 1]
        t0 = dataset.yearlab.index(config.date) + 1
        x, _ = _build_factor_matrix(xraw, t0, blocks)
        x = x[: -config.horizon, :]
        y = y_source[config.horizon :]
        t_total = y.shape[0]
        t0 = t0 - config.horizon
        lags = max(config.plag, config.hlag)
        ylag = mlag2(y2.reshape(-1, 1), config.plag)[lags:t_total, :]
        xlag = mlag2(x, config.hlag)[lags:t0, :]
        z_t = np.hstack((x[lags:t0, :], xlag))
        z_const = np.hstack((np.ones((t0 - lags, 1)), ylag[: t0 - lags, :]))
        y_t = y[lags:]
        yearlab = dataset.yearlab[lags + config.horizon : len(y_t) + lags + config.horizon]
    else:
        dep_var = int(config.dep_var)
        yraw_full = yfcsta(xraw[:, dep_var], 5, config.horizon).reshape(-1)
        yraw_full_lags = dataset.uk_data[:, dep_var].copy()
        y = yraw_full[:-config.horizon]
        yraw_full_lags = yraw_full_lags[:-config.horizon]
        xraw = xraw[:-config.horizon, :]
        t0 = dataset.yearlab.index(config.date) + 1
        x, _ = _build_factor_matrix(xraw, t0, blocks)
        lags = max(config.plag, config.hlag)
        xlag = mlag2(x, config.hlag)[lags:t0, :]
        z_t = np.hstack((x[lags:t0, :], xlag))
        z_const = np.hstack((np.ones((t0 - lags, 1)), yraw_full_lags[: t0 - lags].reshape(-1, 1)))
        y_t = y[lags:]
        yearlab = dataset.yearlab[lags + config.horizon : len(y_t) + lags + config.horizon]

    t = y_t.shape[0]
    t0 = z_t.shape[0]
    n_blocks = z_t.shape[1] // (config.hlag + 1)
    index_temp, index = _all_model_indices(n_blocks, config.plag, config.hlag)
    predictor_names = _predictor_names(names_x[:n_blocks], config.plag, config.hlag)
    k_models = len(index_temp)
    x_t = [np.hstack((z_const, z_t[:, picks])) if picks.size else z_const.copy() for picks in index_temp]

    theta_0_prmean = [np.full((xt.shape[1], 1), config.prior_mean) for xt in x_t]
    theta_0_prvar = [np.asarray([[config.prior_var]]) if xt.shape[1] == 1 else config.prior_var * np.eye(xt.shape[1]) for xt in x_t]

    theta_update = [np.zeros((xt.shape[1], t)) for xt in x_t]
    theta_pred = [np.zeros((xt.shape[1], t)) for xt in x_t]
    s_t = [theta_0_prvar[i].copy() for i in range(k_models)]
    v_t = [np.zeros(t) for _ in range(k_models)]
    y_t_pred = [np.zeros(t) for _ in range(k_models)]
    e_t = [np.zeros(t) for _ in range(k_models)]
    w_t = [np.zeros(t) for _ in range(k_models)]
    prob_pred = np.zeros((t, k_models))
    prob_update = np.zeros((t, k_models))
    log_pl_dma = np.zeros(t)
    y_dma = np.zeros(t)
    y_best = np.zeros(t)
    log_pl = np.zeros(k_models)

    for irep in range(t):
        if irep > 0:
            denominator = np.sum(prob_update[irep - 1, :] ** config.alpha)
        for k in range(k_models):
            if irep == 0:
                theta_pred[k][:, [irep]] = theta_0_prmean[k]
                r_t = (1.0 / config.lamda) * theta_0_prvar[k]
                prob_pred[irep, k] = 1.0 / k_models
            else:
                theta_pred[k][:, [irep]] = theta_update[k][:, [irep - 1]]
                r_t = (1.0 / config.lamda) * s_t[k]
                prob_pred[irep, k] = (prob_update[irep - 1, k] ** config.alpha) / denominator
            xt = x_t[k]
            y_t_pred[k][irep] = float(xt[irep, :] @ theta_pred[k][:, irep])
            e_t[k][irep] = float(y_t[irep] - xt[irep, :] @ theta_pred[k][:, irep])
            xrx = float(xt[irep, :] @ r_t @ xt[irep, :].T)
            if irep == 0:
                a_t = e_t[k][irep] ** 2 - xrx
                v_t[k][irep] = a_t if a_t > 0 else 0.8
            else:
                a_t = (irep / (irep + 1)) * v_t[k][irep - 1] + (1 / (irep + 1)) * (e_t[k][irep] ** 2 - xrx)
                v_t[k][irep] = a_t if a_t > 0 else v_t[k][irep - 1]
            inv_mat = 1.0 / (v_t[k][irep] + xrx)
            theta_update[k][:, [irep]] = theta_pred[k][:, [irep]] + (r_t @ xt[irep, :].reshape(-1, 1)) * inv_mat * e_t[k][irep]
            s_t[k] = r_t - np.outer(r_t @ xt[irep, :], xt[irep, :] @ r_t) * inv_mat
            variance = abs(v_t[k][irep] + xrx)
            mean = float(xt[irep, :] @ theta_pred[k][:, irep])
            f_l = (1 / np.sqrt(2 * np.pi * variance)) * np.exp(-0.5 * (((float(y_t[irep]) - mean) ** 2) / variance))
            w_t[k][irep] = prob_pred[irep, k] * f_l
            log_pl[k] = np.log(f_l) if f_l > 0 else 0.0
        sum_w_t = np.sum([w_t[k][irep] for k in range(k_models)])
        for k in range(k_models):
            prob_update[irep, k] = w_t[k][irep] / sum_w_t
            y_dma[irep] += y_t_pred[k][irep] * prob_update[irep, k]
            log_pl_dma[irep] += log_pl[k] * prob_update[irep, k]

    max_prob = np.max(prob_update, axis=1)
    best_model = np.argmax(prob_update, axis=1)
    for ii in range(t):
        y_best[ii] = y_t_pred[int(best_model[ii])][ii]

    pfact = np.zeros((t, n_blocks))
    for i in range(k_models):
        imod = index[i]
        for j in range(t):
            pgary = prob_update[j, i]
            for ii in range(imod.size - config.plag - 1):
                for jj in range(n_blocks):
                    if imod[config.plag + 1 + ii] == jj + config.plag + 1:
                        pfact[j, jj] += pgary

    expected_size = np.zeros(t)
    for ii in range(t):
        psize = np.zeros(k_models)
        for kk in range(k_models):
            fg = index[kk].size
            gf = (fg - (config.plag + 1)) / (config.hlag + 1) + (config.plag + 1)
            psize[kk] = prob_update[ii, kk] * gf
        expected_size[ii] = np.sum(psize) - (config.plag + 1)

    summary = ForecastSummary(
        msfe=(y_t - y_dma) ** 2,
        mafe=np.abs(y_t - y_dma),
        log_predictive_likelihood=log_pl_dma,
    )
    return DMAResult(
        yearlab=yearlab[:t],
        y_actual=np.asarray(y_t).reshape(-1),
        y_dma=y_dma,
        y_best=y_best,
        best_model=best_model,
        max_prob=max_prob,
        prob_update=prob_update,
        pfact=pfact,
        expected_size=expected_size,
        model_indices=index,
        predictor_names=predictor_names,
        summary=summary,
    )


def root_dma_config(horizon: int = 12) -> DMAConfig:
    """Return the configuration corresponding to ``matlab/DMA_lag.m``."""

    return DMAConfig(horizon=horizon, dep_var=115, date="1996.M1", plag=1, hlag=1, block_variant="root")


def dma11_config(horizon: int = 1) -> DMAConfig:
    """Return the configuration corresponding to ``matlab/DMA_lag11.m``."""

    return DMAConfig(horizon=horizon, dep_var=None, date="1994.M12", plag=2, hlag=1, block_variant="11", price_target_column=1)


def train_dma_config(horizon: int = 1) -> DMAConfig:
    """Return the configuration corresponding to ``matlab/DMA_lag_train.m``."""

    return DMAConfig(horizon=horizon, dep_var=67, date="1995.M12", plag=2, hlag=1, block_variant="train")
