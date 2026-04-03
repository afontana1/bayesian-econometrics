from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.cv import one_standard_error_rule
from ..core.datasets import load_ajr_dataset
from ..core.design import two_stage_least_squares
from ..core.inference import heteroskedastic_se
from ..core.lasso import feasible_post_lasso


@dataclass(frozen=True)
class StageEstimate:
    coefficient: float
    standard_error: float


@dataclass(frozen=True)
class AjrResults:
    first_stage: dict[str, StageEstimate]
    second_stage: dict[str, StageEstimate]
    selected_controls_rule_of_thumb: int
    selected_controls_cv: int


def _estimate_iv(gdp: np.ndarray, exprop: np.ndarray, mort: np.ndarray, controls: np.ndarray) -> tuple[StageEstimate, StageEstimate]:
    z = np.column_stack([mort, controls, np.ones(mort.shape[0])])
    x = np.column_stack([exprop, controls, np.ones(mort.shape[0])])

    first_stage_beta = np.linalg.lstsq(z, exprop.reshape(-1, 1), rcond=None)[0]
    first_stage_residual = exprop.reshape(-1, 1) - z @ first_stage_beta
    first_stage_se = heteroskedastic_se(z, first_stage_residual, np.linalg.inv(z.T @ z))[0][0]

    second_stage_beta = np.linalg.solve(z.T @ x, z.T @ gdp.reshape(-1, 1))
    second_stage_residual = gdp.reshape(-1, 1) - x @ second_stage_beta
    second_stage_se = heteroskedastic_se(z, second_stage_residual, np.linalg.inv(z.T @ x))[0][0]
    return (
        StageEstimate(float(first_stage_beta[0, 0]), float(first_stage_se)),
        StageEstimate(float(second_stage_beta[0, 0]), float(second_stage_se)),
    )


def run() -> AjrResults:
    dataset = load_ajr_dataset().data
    gdp = dataset["GDP"]
    exprop = dataset["Exprop"]
    mort = np.log(dataset["Mort"])
    latitude = dataset["Latitude"]
    africa = dataset["Africa"]
    asia = dataset["Asia"]
    namer = dataset["Namer"]
    samer = dataset["Samer"]

    spline_08 = (latitude - 0.08) * (latitude > 0.08)
    spline_16 = (latitude - 0.16) * (latitude > 0.16)
    spline_24 = (latitude - 0.24) * (latitude > 0.24)
    controls = np.column_stack(
        [
            africa,
            asia,
            namer,
            samer,
            latitude,
            latitude**2,
            latitude**3,
            spline_08,
            spline_16,
            spline_24,
            spline_08**2,
            spline_16**2,
            spline_24**2,
            spline_08**3,
            spline_16**3,
            spline_24**3,
        ]
    )

    baseline_controls = latitude.reshape(-1, 1)
    baseline_first, baseline_second = _estimate_iv(gdp, exprop, mort, baseline_controls)
    all_first, all_second = _estimate_iv(gdp, exprop, mort, controls)

    n, p = controls.shape
    gamma = 0.1 / np.log(n)
    lambda_value = 1.1 * 2 * np.sqrt(2 * n * np.log(2 * (p / gamma)))

    centered_y = gdp - gdp.mean()
    centered_d = exprop - exprop.mean()
    centered_z = mort - mort.mean()
    centered_x = controls - controls.mean(axis=0)

    y_lasso = feasible_post_lasso(centered_y, centered_x, lambda_value=lambda_value, max_iter=100)
    d_lasso = feasible_post_lasso(centered_d, centered_x, lambda_value=lambda_value, max_iter=100)
    z_lasso = feasible_post_lasso(centered_z, centered_x, lambda_value=lambda_value, max_iter=100)
    selected_rule = y_lasso.selected_mask | d_lasso.selected_mask | z_lasso.selected_mask
    selected_controls = controls[:, selected_rule]
    rule_first, rule_second = _estimate_iv(gdp, exprop, mort, selected_controls)

    rng = np.random.default_rng(666333)
    groups = rng.random(n)
    boundaries = np.concatenate(([0.0], np.quantile(groups, np.arange(0.1, 1.0, 0.1)), [1.0]))
    lambda_grid = np.arange(20, 71, dtype=float)
    fold_count = 10
    cv_y = np.zeros((lambda_grid.size, fold_count))
    cv_d = np.zeros((lambda_grid.size, fold_count))
    cv_z = np.zeros((lambda_grid.size, fold_count))

    for lambda_index, candidate_lambda in enumerate(lambda_grid):
        for fold in range(fold_count):
            pred = (groups > boundaries[fold]) & (groups <= boundaries[fold + 1])
            est = ~pred
            x_est = controls[est, :]
            x_pred = controls[pred, :]
            x_centered = x_est - x_est.mean(axis=0)
            models = {
                "y": feasible_post_lasso(gdp[est] - gdp[est].mean(), x_centered, lambda_value=candidate_lambda, max_iter=100),
                "d": feasible_post_lasso(exprop[est] - exprop[est].mean(), x_centered, lambda_value=candidate_lambda, max_iter=100),
                "z": feasible_post_lasso(mort[est] - mort[est].mean(), x_centered, lambda_value=candidate_lambda, max_iter=100),
            }
            for key, series, target in (
                ("y", gdp, cv_y),
                ("d", exprop, cv_d),
                ("z", mort, cv_z),
            ):
                selected = models[key].selected_mask
                design_est = np.column_stack([x_est[:, selected], np.ones(est.sum())])
                design_pred = np.column_stack([x_pred[:, selected], np.ones(pred.sum())])
                prediction = design_pred @ np.linalg.lstsq(design_est, series[est].reshape(-1, 1), rcond=None)[0]
                target[lambda_index, fold] = float(np.square(series[pred].reshape(-1, 1) - prediction).sum())

    lambda_y = one_standard_error_rule(cv_y, lambda_grid, fold_count=fold_count).lambda_value
    lambda_d = one_standard_error_rule(cv_d, lambda_grid, fold_count=fold_count).lambda_value
    lambda_z = one_standard_error_rule(cv_z, lambda_grid, fold_count=fold_count).lambda_value
    cv_selected = (
        feasible_post_lasso(centered_y, centered_x, lambda_value=lambda_y, max_iter=100).selected_mask
        | feasible_post_lasso(centered_d, centered_x, lambda_value=lambda_d, max_iter=100).selected_mask
        | feasible_post_lasso(centered_z, centered_x, lambda_value=lambda_z, max_iter=100).selected_mask
    )
    cv_controls = controls[:, cv_selected]
    cv_first, cv_second = _estimate_iv(gdp, exprop, mort, cv_controls)

    return AjrResults(
        first_stage={
            "baseline": baseline_first,
            "all_controls": all_first,
            "post_lasso": rule_first,
            "cross_validated_post_lasso": cv_first,
        },
        second_stage={
            "baseline": baseline_second,
            "all_controls": all_second,
            "post_lasso": rule_second,
            "cross_validated_post_lasso": cv_second,
        },
        selected_controls_rule_of_thumb=int(selected_rule.sum()),
        selected_controls_cv=int(cv_selected.sum()),
    )
