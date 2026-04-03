from __future__ import annotations

"""Validation rules that mirror the original MATLAB input checks."""

from .config import DMAConfig, SingleModelConfig


def _validate_common(
    intercept: int,
    plag: int,
    hlag: int,
    stationarity: int,
    use_x: int,
    use_other: int,
    miss_treatment: int,
    h_fore: int,
) -> None:
    if intercept not in (0, 1):
        raise ValueError("intercept must be 0 or 1")
    if plag < 0 or int(plag) != plag:
        raise ValueError("plag must be a non-negative integer")
    if hlag < 0 or int(hlag) != hlag:
        raise ValueError("hlag must be a non-negative integer")
    if stationarity not in (1, 2, 3, 4):
        raise ValueError("stationarity must be 1, 2, 3 or 4")
    if use_x not in (1, 2, 3, 4):
        raise ValueError("use_x must be 1, 2, 3 or 4")
    if use_other not in (0, 1):
        raise ValueError("use_other must be 0 or 1")
    if miss_treatment not in (1, 2, 3):
        raise ValueError("miss_treatment must be 1, 2 or 3")
    if h_fore <= 0:
        raise ValueError("h_fore must be positive")


def validate_dma_config(config: DMAConfig) -> None:
    """Validate a DMA configuration before preprocessing or estimation."""

    _validate_common(
        config.intercept,
        config.plag,
        config.hlag,
        config.stationarity,
        config.use_x,
        config.use_other,
        config.miss_treatment,
        config.h_fore,
    )
    if config.apply_dma not in (1, 2, 3):
        raise ValueError("apply_dma must be 1, 2 or 3")
    if config.apply_dma == 3 and config.intercept != 1:
        raise ValueError("apply_dma = 3 requires intercept = 1")
    if config.apply_dma == 2 and config.plag == 0:
        raise ValueError("apply_dma = 2 requires plag > 0")
    if not 0 <= config.lambda_ <= 1:
        raise ValueError("lambda_ must be between 0 and 1")
    if not 0 <= config.alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 <= config.kappa <= 1:
        raise ValueError("kappa must be between 0 and 1")
    if config.forgetting_method not in (1, 2):
        raise ValueError("forgetting_method must be 1 or 2")
    if config.prior_theta not in (1, 2):
        raise ValueError("prior_theta must be 1 or 2")
    if config.initial_v_0 not in (1, 2):
        raise ValueError("initial_v_0 must be 1 or 2")
    if config.initial_dma_weights != 1:
        raise ValueError("initial_dma_weights must be 1")
    if config.expert_opinion not in (1, 2):
        raise ValueError("expert_opinion must be 1 or 2")


def validate_single_model_config(config: SingleModelConfig) -> None:
    """Validate a single-model configuration before estimation."""

    _validate_common(
        config.intercept,
        config.plag,
        config.hlag,
        config.stationarity,
        config.use_x,
        config.use_other,
        config.miss_treatment,
        config.h_fore,
    )
    if not 0 <= config.lambda_ <= 1:
        raise ValueError("lambda_ must be between 0 and 1")
    if not 0 <= config.kappa <= 1:
        raise ValueError("kappa must be between 0 and 1")
