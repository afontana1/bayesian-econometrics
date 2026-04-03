from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.cv import one_standard_error_rule
from ..core.datasets import load_levitt_dataset
from ..core.design import dummy_matrix, find_non_collinear, project_out, recode
from ..core.inference import autocorrelation, cluster_se
from ..core.lasso import feasible_post_lasso


@dataclass(frozen=True)
class CrimeEstimate:
    coefficient: float
    standard_error: float


@dataclass(frozen=True)
class LevittResults:
    baseline: dict[str, CrimeEstimate]
    post_lasso: dict[str, CrimeEstimate]
    autocorrelation_baseline: np.ndarray
    autocorrelation_post_lasso: np.ndarray
    selected_counts: dict[str, int]


def _first_difference_panel(series: np.ndarray, periods: int, units: int) -> np.ndarray:
    return np.diff(series.reshape(periods, units, order="F"), axis=0).reshape(units * (periods - 1), order="F")


def _state_districts(state_codes: np.ndarray) -> np.ndarray:
    mapping = {
        1: 8, 2: 2, 3: 4, 4: 1, 5: 2, 6: 7, 7: 9, 8: 9, 9: 9, 10: 2, 11: 5, 12: 5,
        13: 3, 14: 3, 15: 8, 16: 4, 17: 7, 18: 9, 19: 7, 20: 5, 21: 3, 22: 8, 23: 3,
        24: 2, 25: 3, 26: 2, 27: 7, 28: 6, 29: 2, 30: 6, 31: 9, 32: 3, 33: 5, 34: 4,
        35: 1, 36: 6, 37: 7, 38: 9, 39: 3, 40: 8, 41: 4, 42: 2, 43: 7, 44: 9, 45: 1,
        46: 9, 47: 5, 48: 2,
    }
    return np.array([mapping[int(code)] for code in state_codes], dtype=int)


def _fit_partialled_regression(y: np.ndarray, x: np.ndarray, controls: np.ndarray, groups: np.ndarray, k: int) -> tuple[CrimeEstimate, np.ndarray]:
    x_res = project_out(x.reshape(-1, 1), controls)
    y_res = project_out(y.reshape(-1, 1), controls)
    beta = np.linalg.lstsq(x_res, y_res, rcond=None)[0]
    residuals = y_res - x_res @ beta
    se = cluster_se(x_res, residuals, np.linalg.inv(x_res.T @ x_res), groups, k)[0][0]
    return CrimeEstimate(float(beta[0, 0]), float(se)), residuals.ravel()


def _build_large_control_set(
    dxx: np.ndarray,
    xx: np.ndarray,
    xx_lag: np.ndarray,
    dtime: np.ndarray,
    dt: int,
    dyear: np.ndarray,
    year: np.ndarray,
    state: np.ndarray,
) -> np.ndarray:
    kxx = dxx.shape[1]
    parts = [
        dxx,
        xx_lag,
        xx_lag**2,
        dxx * dtime[:, None],
        dxx * (dtime[:, None] ** 2),
        dxx**2,
        (dxx**2) * dtime[:, None],
        (dxx**2) * (dtime[:, None] ** 2),
    ]
    for start in range(kxx - 1):
        for end in range(start + 1, kxx):
            interaction = dxx[:, start] * dxx[:, end]
            parts.append(interaction[:, None])
            parts.append((interaction * dtime)[:, None])
            parts.append((interaction * (dtime**2))[:, None])

    base_diff = dxx[dyear - 1 == 1, :][:, [0, 1, 2, 3, 4, 5, 7]]
    repeated_diff = np.repeat(base_diff, dt, axis=0)
    repeated_level = np.repeat(xx[year == 1, :], dt, axis=0)
    parts.extend(
        [
            repeated_diff,
            repeated_diff**2,
            repeated_level,
            repeated_level**2,
            repeated_diff * dtime[:, None],
            (repeated_diff**2) * dtime[:, None],
            repeated_level * dtime[:, None],
            (repeated_level**2) * dtime[:, None],
            repeated_diff * (dtime[:, None] ** 2),
            (repeated_diff**2) * (dtime[:, None] ** 2),
            repeated_level * (dtime[:, None] ** 2),
            (repeated_level**2) * (dtime[:, None] ** 2),
        ]
    )
    state_dummies = dummy_matrix(recode(state), drop_first=False)
    projected = state_dummies @ np.linalg.lstsq(state_dummies, xx, rcond=None)[0]
    state_means = np.repeat(projected[year == 1, :], dt, axis=0)
    parts.extend(
        [
            state_means,
            state_means**2,
            state_means * dtime[:, None],
            state_means * (dtime[:, None] ** 2),
            (state_means**2) * dtime[:, None],
            (state_means**2) * (dtime[:, None] ** 2),
        ]
    )
    return np.column_stack(parts)


def run() -> LevittResults:
    data = load_levitt_dataset().data
    keep = (data["statenum"] != 9) & (data["statenum"] != 2) & (data["statenum"] != 12)
    data = data[keep]
    valid_years = (data["year"] >= 85) & (data["year"] <= 97)
    data = data[valid_years]

    year = data["year"].astype(int) - 84
    state = recode(data["statenum"].astype(int))
    y_viol = data["lpc_viol"]
    y_prop = data["lpc_prop"]
    y_murd = data["lpc_murd"]
    x_viol = data["efaviol"]
    x_prop = data["efaprop"]
    x_murd = data["efamurd"]
    xx = np.column_stack([data[name] for name in data.dtype.names[9:]])
    t = int(year.max())
    n = int(state.max())
    districts = _state_districts(state)

    dy_viol = _first_difference_panel(y_viol, t, n)
    dx_viol = _first_difference_panel(x_viol, t, n)
    dy_prop = _first_difference_panel(y_prop, t, n)
    dx_prop = _first_difference_panel(x_prop, t, n)
    dy_murd = _first_difference_panel(y_murd, t, n)
    dx_murd = _first_difference_panel(x_murd, t, n)
    dxx = np.column_stack([_first_difference_panel(xx[:, index], t, n) for index in range(xx.shape[1])])

    index = year > 1
    dyear = year[index]
    dstate = state[index]
    dtime = recode(dyear)
    dt = int(dtime.max())
    xx_lag = xx[year < t, :]
    controls = np.column_stack([dxx, dummy_matrix(recode(dyear), drop_first=False)])
    parameter_count = controls.shape[1] + 1

    baseline = {}
    baseline_residuals = []
    for label, outcome, treatment in (
        ("violence", dy_viol, dx_viol),
        ("property", dy_prop, dx_prop),
        ("murder", dy_murd, dx_murd),
    ):
        estimate, residuals = _fit_partialled_regression(outcome, treatment, controls, dstate, parameter_count)
        baseline[label] = estimate
        baseline_residuals.append(residuals)

    scale_columns = {3: 100.0, 4: 100.0, 5: 10_000.0, 7: 100.0}
    for column, scale in scale_columns.items():
        xx[:, column] /= scale
        xx_lag[:, column] /= scale
        dxx[:, column] /= scale

    dtime_scaled = dtime / dt
    z_base = _build_large_control_set(dxx, xx, xx_lag, dtime_scaled, dt, dyear, year, state)
    time_dummies = dummy_matrix(dtime, drop_first=False)
    z_base = project_out(z_base, time_dummies)
    dx_v = project_out(dx_viol.reshape(-1, 1), time_dummies)
    dx_p = project_out(dx_prop.reshape(-1, 1), time_dummies)
    dx_m = project_out(dx_murd.reshape(-1, 1), time_dummies)
    dy_v = project_out(dy_viol.reshape(-1, 1), time_dummies)
    dy_p = project_out(dy_prop.reshape(-1, 1), time_dummies)
    dy_m = project_out(dy_murd.reshape(-1, 1), time_dummies)

    def expand(base: np.ndarray, diff_treatment: np.ndarray, level_treatment: np.ndarray) -> np.ndarray:
        initial_diff = np.repeat(diff_treatment[dyear - 1 == 1], dt, axis=0).reshape(-1, 1)
        initial_level = np.repeat(level_treatment[year == 1], dt, axis=0).reshape(-1, 1)
        return np.column_stack(
            [
                base,
                initial_diff,
                initial_diff**2,
                initial_diff * dtime_scaled[:, None],
                (initial_diff**2) * dtime_scaled[:, None],
                initial_diff * (dtime_scaled[:, None] ** 2),
                (initial_diff**2) * (dtime_scaled[:, None] ** 2),
                initial_level,
                initial_level**2,
                initial_level * dtime_scaled[:, None],
                (initial_level**2) * dtime_scaled[:, None],
                initial_level * (dtime_scaled[:, None] ** 2),
                (initial_level**2) * (dtime_scaled[:, None] ** 2),
            ]
        )

    z_viol = expand(z_base, dx_viol, x_viol)
    z_prop = expand(z_base, dx_prop, x_prop)
    z_murd = expand(z_base, dx_murd, x_murd)
    z_viol = z_viol[:, find_non_collinear(z_viol)]
    z_prop = z_prop[:, find_non_collinear(z_prop)]
    z_murd = z_murd[:, find_non_collinear(z_murd)]

    lambda_v = 1.1 * 2 * np.sqrt(2 * dt * n * np.log(2 * (z_viol.shape[1] / 0.05)))
    lambda_p = 1.1 * 2 * np.sqrt(2 * dt * n * np.log(2 * (z_prop.shape[1] / 0.05)))
    lambda_m = 1.1 * 2 * np.sqrt(2 * dt * n * np.log(2 * (z_murd.shape[1] / 0.05)))

    post_lasso = {}
    post_lasso_residuals = []
    selected_counts = {}
    for label, dx_target, dy_target, z_matrix, lambda_value in (
        ("violence", dx_v, dy_v, z_viol, lambda_v),
        ("property", dx_p, dy_p, z_prop, lambda_p),
        ("murder", dx_m, dy_m, z_murd, lambda_m),
    ):
        dx_result = feasible_post_lasso(dx_target, z_matrix, lambda_value=lambda_value, max_iter=100, ups_tol=1e-4)
        dy_result = feasible_post_lasso(dy_target, z_matrix, lambda_value=lambda_value, max_iter=100, ups_tol=1e-4)
        selected = dx_result.selected_mask | dy_result.selected_mask
        design = np.column_stack([dx_target, z_matrix[:, selected]])
        beta = np.linalg.lstsq(design, dy_target, rcond=None)[0]
        residuals = dy_target - design @ beta
        se = cluster_se(design, residuals, np.linalg.inv(design.T @ design), dstate)[0][0]
        post_lasso[label] = CrimeEstimate(float(beta[0, 0]), float(se))
        post_lasso_residuals.append(residuals.ravel())
        selected_counts[label] = int(selected.sum())

    return LevittResults(
        baseline=baseline,
        post_lasso=post_lasso,
        autocorrelation_baseline=np.column_stack([autocorrelation(residuals, 20)[1:4] for residuals in baseline_residuals]),
        autocorrelation_post_lasso=np.array([autocorrelation(residuals, 20)[1] for residuals in post_lasso_residuals]),
        selected_counts=selected_counts,
    )
