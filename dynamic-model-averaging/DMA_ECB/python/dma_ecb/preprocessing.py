from __future__ import annotations

"""Preprocessing pipeline for turning raw ECB data into model-ready arrays."""

import numpy as np

from .config import DMAConfig, SingleModelConfig
from .io_utils import load_raw_data
from .transforms import mlag2, transx, yfcst
from .types import PreparedData


def _select_xindex(use_x: int, count: int) -> list[int]:
    if use_x == 1:
        return list(range(count))
    if use_x == 2:
        return [0, 1, 2, 3, 4, 5, 6]
    if use_x == 3:
        return [7, 8, 9, 10, 11]
    if use_x == 4:
        return []
    raise ValueError(f"Unsupported use_x: {use_x}")


def _stationarity_codes(stationarity: int, tcode1: np.ndarray, tcode2: np.ndarray, use_other: int) -> tuple[np.ndarray, int]:
    if stationarity == 1:
        return tcode1, 2
    if stationarity == 2:
        return tcode2, 1
    if stationarity == 3:
        return np.ones_like(tcode2), 1 if use_other == 1 else 0
    raise ValueError(f"Unsupported stationarity setting: {stationarity}")


def effective_variable_names(intercept: int, plag: int, hlag: int, h_fore: int, names_x: list[str]) -> list[str]:
    """Create display names for the regressors that appear in the model."""

    names_ary = [f"ARY_{{t-{h_fore + ii - 1}}}" for ii in range(1, plag + 1)]
    names_arx: list[str] = []
    for ii in range(hlag + 1):
        for name in names_x:
            names_arx.append(f"{name}_{{t-{h_fore + ii}}}")
    return (["intercept"] if intercept == 1 else []) + names_ary + names_arx


def prepare_data(config: DMAConfig | SingleModelConfig, apply_dma: int) -> PreparedData:
    """Load, transform, trim, and partition the data for estimation.

    The resulting arrays match the MATLAB layout:
    - `y_t` is the direct `h_fore`-step-ahead inflation target
    - `z_unrestricted` contains regressors always included in every model
    - `z_t` contains regressors whose inclusion is allowed to vary by model
    """

    raw = load_raw_data(config.data_dir)
    tcode, correct = _stationarity_codes(config.stationarity, raw.tcode1, raw.tcode2, config.use_other)

    xtempraw = np.zeros_like(raw.xdata, dtype=float)
    for idx in range(raw.xdata.shape[1]):
        start = raw.sample_begin[idx] - 1
        transformed = transx(raw.xdata[start:, idx], int(tcode[idx]))
        xtempraw[start:, idx] = 4 * transformed if int(tcode[idx]) in (5, 6) else transformed

    othertempraw = np.zeros_like(raw.otherdata, dtype=float)
    tcode_other = np.ones_like(raw.tcode_other)
    for idx in range(raw.otherdata.shape[1]):
        start = raw.sample_begin_other[idx] - 1
        transformed = transx(raw.otherdata[start:, idx], int(tcode_other[idx]))
        othertempraw[start:, idx] = 4 * transformed if int(tcode_other[idx]) in (5, 6) else transformed

    hicp_sa_4lags = 4 * transx(raw.hicp_sa, 5)
    hicp_sa_4dependent = (4 / config.h_fore) * yfcst(raw.hicp_sa, 5, config.h_fore)

    xtempraw = xtempraw[correct:, :]
    othertempraw = othertempraw[correct:, :]
    hicp_sa_4lags = hicp_sa_4lags[correct:]
    hicp_sa_4dependent = hicp_sa_4dependent[correct:]
    yearlab = raw.yearlab[correct:]

    xindex = _select_xindex(config.use_x, raw.xdata.shape[1])
    if config.miss_treatment == 2 and xindex:
        tt = int(raw.sample_begin[xindex].max()) - 1
        xtempraw = xtempraw[tt:, :]
        othertempraw = othertempraw[tt:, :]
        hicp_sa_4lags = hicp_sa_4lags[tt:]
        hicp_sa_4dependent = hicp_sa_4dependent[tt:]
        yearlab = yearlab[tt:]

    y = hicp_sa_4dependent
    if config.use_other == 0:
        x = xtempraw[:, xindex] if xindex else np.zeros((xtempraw.shape[0], 0))
        names_x = [raw.names_x[idx] for idx in xindex]
    else:
        otherindex = [0, 2, 3, 5]
        monetary = xtempraw[:, xindex] if xindex else np.zeros((xtempraw.shape[0], 0))
        x = np.column_stack((othertempraw[:, otherindex], monetary))
        names_x = [raw.names_other[idx] for idx in otherindex] + [raw.names_x[idx] for idx in xindex]

    t_total = y.shape[0]
    h = x.shape[1]
    lags = max(config.plag, config.hlag)

    if config.plag > 0:
        ylag = hicp_sa_4lags.reshape(-1, 1)
        if config.plag > 1:
            ylag = np.column_stack((ylag, mlag2(hicp_sa_4lags.reshape(-1, 1), config.plag - 1)))
        ylag = ylag[lags:, :]
    else:
        ylag = np.zeros((t_total - lags, 0))

    xlag = mlag2(x, config.hlag) if config.hlag > 0 else np.zeros((t_total, 0))
    xlag = xlag[lags:, :]

    if apply_dma == 1:
        # DMA only over exogenous variables. The intercept and inflation lags,
        # if present, stay in the unrestricted block.
        z_t = np.column_stack((x[lags:t_total, :], xlag)) if (h > 0 or xlag.shape[1] > 0) else np.zeros((t_total - lags, 0))
        z_unrestricted = np.column_stack((np.ones((t_total - lags, 1)), ylag)) if config.intercept == 1 else ylag
    elif apply_dma == 2:
        # DMA over exogenous variables and dependent-variable lags.
        parts = [ylag]
        if h > 0:
            parts.append(x[lags:t_total, :])
        if xlag.shape[1] > 0:
            parts.append(xlag)
        z_t = np.column_stack(parts) if parts else np.zeros((t_total - lags, 0))
        z_unrestricted = np.ones((t_total - lags, 1)) if config.intercept == 1 else np.zeros((t_total - lags, 0))
    elif apply_dma == 3:
        # DMA over the full regressor set, including the intercept.
        parts = []
        if config.intercept == 1:
            parts.append(np.ones((t_total - lags, 1)))
        if ylag.shape[1] > 0:
            parts.append(ylag)
        if h > 0:
            parts.append(x[lags:t_total, :])
        if xlag.shape[1] > 0:
            parts.append(xlag)
        z_t = np.column_stack(parts) if parts else np.zeros((t_total - lags, 0))
        z_unrestricted = np.zeros((t_total - lags, 0))
    else:
        raise ValueError(f"Unsupported apply_dma: {apply_dma}")

    y_t = y[lags:]
    yearlab = yearlab[lags:]
    t = y_t.shape[0] - config.h_fore
    yearlab = yearlab[:t]

    return PreparedData(
        y_t=y_t.reshape(-1),
        z_t=z_t,
        z_unrestricted=z_unrestricted,
        yearlab=yearlab,
        xnames=effective_variable_names(config.intercept, config.plag, config.hlag, config.h_fore, names_x),
        t=t,
        m=int(config.intercept + config.plag + h * (config.hlag + 1)),
        h=h,
    )
