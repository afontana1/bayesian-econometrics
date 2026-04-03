"""Synthetic data generation for the HD treatment-effect experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class HDTESimulationConfig:
    """Configuration for the high-dimensional treatment-effect simulator.

    Attributes
    ----------
    n:
        Number of observations.
    p:
        Number of candidate controls.
    corr:
        Correlation design flag. ``0`` gives independent controls and ``1``
        gives Toeplitz correlation.
    htrs:
        Heteroskedasticity flag. ``0`` is homoskedastic and ``1`` enables
        the heteroskedastic design.
    q:
        Fraction of controls designated as signal variables.
    r2_t:
        Target signal strength in the treatment equation.
    r2_y:
        Target signal strength in the outcome equation.
    sigma_x:
        Scale of the predictor distribution.
    rho:
        Toeplitz correlation decay parameter when ``corr=1``.
    seed:
        Random seed for reproducible simulation.
    """

    n: int = 100
    p: int = 200
    corr: int = 0
    htrs: int = 0
    q: float = 0.04
    r2_t: float = 0.8
    r2_y: float = 0.8
    sigma_x: float = 1.0
    rho: float = 0.5
    seed: int | None = None


def generate_hdte_data(
    config: HDTESimulationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a treatment-effect design matching the MATLAB experiment.

    Parameters
    ----------
    config:
        Simulation settings defining sample size, correlation structure, and
        signal strengths.

    Returns
    -------
    y:
        Outcome vector.
    treatment:
        Simulated treatment assignment/intensity.
    x:
        Covariate matrix.
    ind_x:
        Boolean indicator matrix describing confounder/instrument groupings.
    """
    rng = np.random.default_rng(config.seed)
    n, p = config.n, config.p

    if config.corr == 0:
        x = config.sigma_x * rng.standard_normal((n, p))
        c = None
    elif config.corr == 1:
        grid = np.arange(p)
        c = config.rho ** np.abs(np.subtract.outer(grid, grid))
        x = rng.standard_normal((n, p)) @ np.linalg.cholesky(c)
    else:
        raise ValueError("config.corr must be 0 or 1")

    num_im_x = int(p * config.q)
    if num_im_x % 8 != 0:
        raise ValueError("p * q must be divisible by 8")

    ind_x = np.zeros((p, 4), dtype=bool)
    quarter = num_im_x // 4
    ind_x[:quarter, 0] = True
    ind_x[quarter : 2 * quarter, 1] = True
    ind_x[2 * quarter : 3 * quarter, 2] = True
    ind_x[3 * quarter : 4 * quarter, 3] = True

    psi_base = np.zeros(p, dtype=float)
    beta_base = np.zeros(p, dtype=float)
    alternating = np.where(np.arange(p) % 2 == 0, 1.0, -1.0)

    mask_psi = ind_x[:, 0] | ind_x[:, 1] | ind_x[:, 2]
    psi_base[mask_psi] = alternating[mask_psi]
    beta_base[ind_x[:, 0]] = alternating[ind_x[:, 0]]
    beta_base[ind_x[:, 1]] = 0.3 * alternating[ind_x[:, 1]]
    beta_base[ind_x[:, 3]] = alternating[ind_x[:, 3]]
    beta_base[num_im_x:] = 0.1 * rng.standard_normal(p - num_im_x)

    if c is None:
        signal_t = np.linalg.norm(config.sigma_x * psi_base) ** 2
        signal_y = np.linalg.norm(config.sigma_x * beta_base) ** 2
    else:
        chol = np.linalg.cholesky(c)
        signal_t = np.linalg.norm(chol @ psi_base) ** 2
        signal_y = np.linalg.norm(chol @ beta_base) ** 2

    c_t = np.sqrt((1.0 / signal_t) * (config.r2_t / (1.0 - config.r2_t)))
    c_y = np.sqrt((1.0 / signal_y) * (config.r2_y / (1.0 - config.r2_y)))
    psi = c_t * psi_base
    beta = c_y * beta_base

    # The treatment effect is fixed at one in the original simulation setup.
    beta_all = np.concatenate([[0.0, 1.0], beta])
    if config.htrs == 0:
        v = rng.standard_normal(n)
        epsilon = rng.standard_normal(n)
        treatment = x @ psi + v
        y = np.column_stack([np.ones(n), treatment, x]) @ beta_all + epsilon
    else:
        sigma_t_htrs = np.sqrt(((1.0 + x @ psi_base) ** 2) / np.mean((1.0 + x @ psi_base) ** 2))
        v = sigma_t_htrs * rng.standard_normal(n)
        treatment = x @ psi + v
        x_all = np.column_stack([np.ones(n), treatment, x])
        sigma_y_htrs = np.sqrt(
            ((1.0 + x_all @ np.concatenate([[0.0, 1.0], beta_base])) ** 2)
            / np.mean((1.0 + x_all @ np.concatenate([[0.0, 1.0], beta_base])) ** 2)
        )
        y = x_all @ beta_all + sigma_y_htrs * rng.standard_normal(n)

    return y, treatment, x, ind_x
