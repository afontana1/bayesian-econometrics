from __future__ import annotations

"""Matrix-construction utilities used by the panel-VAR estimators."""

import itertools

import numpy as np


def lag_matrix(y: np.ndarray, lags: int) -> np.ndarray:
    """Construct a block lag matrix in MATLAB-compatible column ordering."""
    rows, cols = y.shape
    out = np.zeros((rows, cols * lags), dtype=float)
    for lag in range(1, lags + 1):
        out[lag:, (lag - 1) * cols : lag * cols] = y[: rows - lag, :]
    return out


def create_rhs_noint(y_lagged: np.ndarray, dimension: int, lags: int, total_rows: int) -> tuple[np.ndarray, int]:
    """Build the stacked state-space regression matrix without intercepts.

    The output matches the layout used by the original MATLAB code for
    no-intercept coefficient stacks.
    """

    k = lags * (dimension**2)
    x_t = np.zeros(((total_rows - lags) * dimension, k), dtype=float)
    for idx in range(total_rows - lags):
        blocks = []
        for lag in range(lags):
            x_temp = y_lagged[idx, lag * dimension : (lag + 1) * dimension]
            blocks.append(np.kron(np.eye(dimension), x_temp))
        x_t[idx * dimension : (idx + 1) * dimension, :] = np.hstack(blocks)
    return x_t, k


def create_rhs(y_lagged: np.ndarray, dimension: int, lags: int, total_rows: int) -> tuple[np.ndarray, int]:
    """Build the stacked state-space regression matrix with intercepts."""
    k = dimension + lags * (dimension**2)
    x_t = np.zeros(((total_rows - lags) * dimension, k), dtype=float)
    for idx in range(total_rows - lags):
        blocks = [np.eye(dimension)]
        for lag in range(lags):
            x_temp = y_lagged[idx, lag * dimension : (lag + 1) * dimension]
            blocks.append(np.kron(np.eye(dimension), x_temp))
        x_t[idx * dimension : (idx + 1) * dimension, :] = np.hstack(blocks)
    return x_t, k


def create_ksi(n_cross_sections: int, n_variables_per_section: int, state_size: int) -> tuple[np.ndarray, int]:
    """Create the Canova-Ciccarelli loading matrix for pooled coefficient states."""
    ng = n_cross_sections * n_variables_per_section
    i_vec = np.zeros((ng, n_cross_sections))
    for idx in range(n_cross_sections):
        i_vec[idx * n_variables_per_section : (idx + 1) * n_variables_per_section, idx] = 1.0

    j_vec = np.zeros((ng, n_variables_per_section))
    for idx in range(n_variables_per_section):
        j_vec[idx::n_variables_per_section, idx] = 1.0

    ksi_2 = np.zeros((state_size - ng, n_cross_sections))
    for idx in range(n_cross_sections):
        start = idx * ng * n_variables_per_section
        end = (idx + 1) * ng * n_variables_per_section
        ksi_2[start:end, idx] = np.tile(i_vec[:, idx], n_variables_per_section)

    index_vec = np.zeros((ng * n_variables_per_section, n_variables_per_section))
    for idx in range(n_variables_per_section):
        index_vec[idx * ng : (idx + 1) * ng, idx] = j_vec[:, idx]

    ksi_3 = np.tile(index_vec, (n_cross_sections, 1))
    ksi_4 = np.ones((state_size, 1))
    ksi_all = np.hstack((ksi_2, ksi_3, ksi_4))
    return ksi_all, ksi_all.shape[1]


def create_ksi_dps(
    n_cross_sections: int,
    n_variables_per_section: int,
    lags: int,
    ksi_option: int,
) -> tuple[np.ndarray, int]:
    """Create the loading matrix used by the large-TVPPVAR DPS/DMA variants.

    Only the primary `KSI_option == 1` variant is currently implemented in
    Python. This is the structured representation used by the reusable TVP
    support components.
    """

    ng = n_cross_sections * n_variables_per_section
    k = ng + ng**2
    k2 = ng + lags * ng**2

    i_vec = np.zeros((ng, n_cross_sections))
    for idx in range(n_cross_sections):
        i_vec[idx * n_variables_per_section : (idx + 1) * n_variables_per_section, idx] = 1.0

    j_vec = np.zeros((ng, n_variables_per_section))
    for idx in range(n_variables_per_section):
        j_vec[idx::n_variables_per_section, idx] = 1.0

    ksi_2 = np.zeros((k - ng, n_cross_sections))
    for idx in range(n_cross_sections):
        start = idx * ng * n_variables_per_section
        end = (idx + 1) * ng * n_variables_per_section
        ksi_2[start:end, idx] = np.tile(i_vec[:, idx], n_variables_per_section)

    index_vec = np.zeros((ng * n_variables_per_section, n_variables_per_section))
    for idx in range(n_variables_per_section):
        index_vec[idx * ng : (idx + 1) * ng, idx] = j_vec[:, idx]

    ksi_6 = np.zeros((k - ng, n_variables_per_section))
    for ii in range(n_variables_per_section):
        indices = np.arange((ng + 1) * ii, ng * ng + n_variables_per_section + ii, ng + 1)
        ksi_6[indices, ii] = 1.0

    ksi_3 = np.tile(index_vec, (n_cross_sections, 1))
    ksi_2 = np.vstack((np.zeros((ng, n_cross_sections)), np.tile(ksi_2, (lags, 1))))
    ksi_3 = np.vstack((np.zeros((ng, n_variables_per_section)), np.tile(ksi_3, (lags, 1))))
    ksi_4 = np.vstack((np.zeros((ng, 1)), np.ones((k2 - ng, 1))))
    ksi_5 = np.zeros((k2, ng))
    ksi_5[:ng, :ng] = np.eye(ng)
    ksi_6 = np.vstack((np.zeros((ng, n_variables_per_section)), np.tile(ksi_6, (lags, 1))))

    if ksi_option == 1:
        ksi_all = np.hstack((ksi_5, ksi_2, ksi_3, ksi_4, ksi_6))
    else:
        raise ValueError(f"Unsupported KSI option: {ksi_option}")
    return ksi_all, ksi_all.shape[1]


def cross_sectional_restriction_indices(
    n_cross_sections: int,
    n_variables_per_section: int,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Return grouped coefficient indices for SSSS shrinkage restrictions.

    The returned index sets identify:
    - dynamic interdependence restriction groups, and
    - cross-sectional homogeneity restriction pairs.
    """

    ng = n_cross_sections * n_variables_per_section
    index_restriction = np.zeros((n_variables_per_section, n_variables_per_section, n_cross_sections**2), dtype=int)
    index_var = np.zeros((n_variables_per_section, n_variables_per_section, n_cross_sections), dtype=int)

    for country in range(n_cross_sections):
        index_temp = np.arange(country * n_variables_per_section, (country + 1) * n_variables_per_section)
        for variable in range(n_variables_per_section):
            index_var[variable, :, country] = index_temp + variable * ng

    for country in range(n_cross_sections):
        start = country * n_cross_sections
        stop = (country + 1) * n_cross_sections
        index_restriction[:, :, start:stop] = index_var + country * n_cross_sections * n_variables_per_section**2

    cs_index = np.arange(0, n_cross_sections**2, n_cross_sections + 1)
    di_index = np.setdiff1d(np.arange(n_cross_sections**2), cs_index)
    index_cs = index_restriction[:, :, cs_index]
    index_restr_di = index_restriction[:, :, di_index]

    pairs = list(itertools.combinations(range(n_cross_sections), 2))
    index_restr_cs: list[np.ndarray] = []
    for left, right in pairs:
        temp1 = index_cs[:, :, left]
        temp2 = index_cs[:, :, right]
        index_restr_cs.append(np.column_stack((temp1.reshape(-1), temp2.reshape(-1))))

    return index_restr_di, index_restr_cs, np.asarray(pairs, dtype=int)
