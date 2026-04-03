from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def as_column(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    return array.reshape(-1, 1)


def recode(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values).ravel()
    unique_values = np.unique(array)
    mapping = {value: index + 1 for index, value in enumerate(unique_values.tolist())}
    return np.array([mapping[value] for value in array], dtype=int)


def dummy_matrix(values: np.ndarray, drop_first: bool = False) -> np.ndarray:
    coded = recode(values)
    categories = int(coded.max())
    columns = []
    start = 2 if drop_first else 1
    for level in range(start, categories + 1):
        columns.append((coded == level).astype(float))
    if not columns:
        return np.empty((coded.shape[0], 0))
    return np.column_stack(columns)


def project_out(matrix: np.ndarray, controls: np.ndarray) -> np.ndarray:
    if controls.size == 0:
        return np.asarray(matrix, dtype=float)
    coefficients, *_ = np.linalg.lstsq(controls, matrix, rcond=None)
    return np.asarray(matrix, dtype=float) - controls @ coefficients


def ols_coefficients(design: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(design, outcome, rcond=None)
    return coefficients


def find_non_collinear(matrix: np.ndarray, tolerance: float = 1e-16) -> np.ndarray:
    keep = list(range(matrix.shape[1]))
    for reverse_index in range(matrix.shape[1] - 1, -1, -1):
        candidate = keep.index(reverse_index) if reverse_index in keep else None
        if candidate is None:
            continue
        use = [index for index in keep if index != reverse_index]
        if not use:
            continue
        target = matrix[:, reverse_index]
        basis = matrix[:, use]
        fitted = basis @ np.linalg.pinv(basis.T @ basis) @ (basis.T @ target)
        residual = target - fitted
        if float(residual @ residual) / float(target @ target) < tolerance:
            keep.remove(reverse_index)
    return np.array(sorted(keep), dtype=int)


@dataclass(frozen=True)
class IvResult:
    beta: float
    standard_error: float
    first_stage_beta: float
    first_stage_standard_error: float


def two_stage_least_squares(
    outcome: np.ndarray,
    endogenous: np.ndarray,
    instruments: np.ndarray,
    se_function,
) -> IvResult:
    y = as_column(outcome)
    d = as_column(endogenous)
    z = np.asarray(instruments, dtype=float)

    first_stage = np.linalg.inv(z.T @ z) @ (z.T @ d)
    first_stage_residual = d - z @ first_stage
    first_stage_se = se_function(z, first_stage_residual, np.linalg.inv(z.T @ z))[0][0]

    middle_inverse = np.linalg.inv((d.T @ z) @ np.linalg.inv(z.T @ z) @ (z.T @ d))
    beta = middle_inverse @ ((d.T @ z) @ np.linalg.inv(z.T @ z) @ (z.T @ y))
    second_stage_residual = y - d @ beta
    second_stage_se = se_function(
        z,
        second_stage_residual,
        middle_inverse @ ((d.T @ z) @ np.linalg.inv(z.T @ z)),
    )[0][0]
    return IvResult(
        beta=float(beta[0, 0]),
        standard_error=float(second_stage_se),
        first_stage_beta=float(first_stage[0, 0]),
        first_stage_standard_error=float(first_stage_se),
    )
