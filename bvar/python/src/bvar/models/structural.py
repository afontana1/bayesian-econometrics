"""Structural Bayesian VAR with sign restrictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm

from bvar.utils import lag_matrix


def prepare_bvar_matrices(y: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Create the regression matrices used by the structural BVAR code."""

    y = np.asarray(y, dtype=float)
    t_raw, n_series = y.shape
    y_lag = lag_matrix(y, lags)
    x = np.column_stack([np.ones(t_raw - lags), y_lag[lags:, :]])
    y_target = y[lags:, :]
    t_obs = y_target.shape[0]
    kk = x.shape[1]
    return y_target, x, n_series, t_obs, kk


@dataclass(frozen=True)
class StructuralBVARFitResult:
    """Posterior summaries for the sign-restricted structural BVAR."""

    beta: np.ndarray
    sigma: np.ndarray
    loadings: np.ndarray
    factors: np.ndarray
    irf_median: np.ndarray
    irf_lower: np.ndarray
    irf_upper: np.ndarray
    dic: float


class SignRestrictedSVARModel:
    """Gibbs sampler for a structural BVAR with sign restrictions."""

    def __init__(
        self,
        name: str = "Sign-Restricted-SVAR",
        lags: int = 5,
        nhor: int = 24,
        ngibbs: int = 2000,
        nburn: int = 200,
        nthin: int = 10,
    ):
        self.name = name
        self.lags = lags
        self.nhor = nhor
        self.ngibbs = ngibbs
        self.nburn = nburn
        self.nthin = nthin

    def fit_structural(self, y: np.ndarray, sign_restrictions: np.ndarray) -> StructuralBVARFitResult:
        """Fit the sign-restricted structural BVAR."""

        y_target, x, n_series, t_obs, kk = prepare_bvar_matrices(y, self.lags)
        n_shocks = sign_restrictions.shape[1]
        beta_ols = np.linalg.lstsq(x, y_target, rcond=None)[0]
        yhat = y_target - x @ beta_ols
        _, _, vh = np.linalg.svd((yhat - yhat.mean(axis=0)) / np.where(yhat.std(axis=0, ddof=0) == 0.0, 1.0, yhat.std(axis=0, ddof=0)), full_matrices=False)
        factors = yhat @ vh[:n_shocks, :].T
        factors = (factors - factors.mean(axis=0)) / np.where(factors.std(axis=0, ddof=0) == 0.0, 1.0, factors.std(axis=0, ddof=0))
        loadings = np.eye(n_series, n_shocks, dtype=float)
        residual_variances = np.ones(n_series, dtype=float)

        saved_beta = []
        saved_sigma = []
        saved_loadings = []
        saved_factors = []
        saved_irf = []
        d_theta = []
        c = -t_obs * n_series / 2.0 * np.log(2.0 * np.pi)

        for iteration in range(self.ngibbs + self.nburn):
            y_til = y_target - factors @ loadings.T
            sigma = np.zeros((n_series, n_series), dtype=float)
            beta_mat = np.zeros((kk, n_series), dtype=float)
            for eq in range(n_series):
                prior_precision = np.eye(kk) / 10.0
                post_precision = prior_precision + (x.T @ x) / max(residual_variances[eq], 1e-8)
                post_mean = np.linalg.solve(post_precision, (x.T @ y_til[:, eq]) / max(residual_variances[eq], 1e-8))
                post_cov = np.linalg.inv(post_precision)
                beta_draw = post_mean + np.linalg.cholesky(post_cov).T @ np.random.randn(kk)
                beta_mat[:, eq] = beta_draw
                resid = y_til[:, eq] - x @ beta_draw
                residual_variances[eq] = max((resid @ resid) / t_obs, 1e-8)
                sigma[eq, eq] = residual_variances[eq]

            yhat = y_target - x @ beta_mat
            loadings_precision = loadings.T @ np.diag(1.0 / residual_variances) @ loadings + np.eye(n_shocks)
            loadings_cov_factor = np.linalg.inv(loadings_precision)
            factors_mean = yhat @ np.diag(1.0 / residual_variances) @ loadings @ loadings_cov_factor
            factors = factors_mean + np.random.randn(t_obs, n_shocks) @ np.linalg.cholesky(loadings_cov_factor).T
            factors = (factors - factors.mean(axis=0)) / np.where(factors.std(axis=0, ddof=0) == 0.0, 1.0, factors.std(axis=0, ddof=0))

            for i in range(n_series):
                lvar = np.diag(np.full(n_shocks, 0.01)) + (factors.T @ factors) / max(residual_variances[i], 1e-8)
                lbar = np.linalg.solve(lvar, (factors.T @ yhat[:, i]) / max(residual_variances[i], 1e-8))
                for j in range(n_shocks):
                    ss = np.sqrt(1.0 / lvar[j, j])
                    mean_j = lbar[j]
                    restriction = sign_restrictions[i, j]
                    if i == j:
                        loadings[i, j] = 1.0
                    elif restriction == 1:
                        a, b = (0.0 - mean_j) / ss, (10000.0 - mean_j) / ss
                        loadings[i, j] = mean_j + ss * truncnorm.rvs(a, b)
                    elif restriction == -1:
                        a, b = (-10000.0 - mean_j) / ss, (0.0 - mean_j) / ss
                        loadings[i, j] = mean_j + ss * truncnorm.rvs(a, b)
                    elif restriction == 0:
                        loadings[i, j] = 0.0
                    else:
                        loadings[i, j] = mean_j + ss * np.random.randn()

            sse2 = np.sum((yhat - factors @ loadings.T) ** 2, axis=0)
            shape = (1.0 + t_obs) / 2.0
            scale = 2.0 / (0.01 + sse2)
            inv_r = np.random.gamma(shape=shape, scale=scale)
            residual_variances = 1.0 / inv_r
            sigma = loadings @ np.cov(factors, rowvar=False) @ loadings.T + np.diag(residual_variances)

            if iteration >= self.nburn and ((iteration - self.nburn) % self.nthin == 0):
                saved_beta.append(beta_mat.copy())
                saved_sigma.append(sigma.copy())
                saved_loadings.append(loadings.copy())
                saved_factors.append(factors.copy())

                b_comp = np.block(
                    [
                        [beta_mat[1:, :].T],
                        [np.eye(n_series * (self.lags - 1)), np.zeros((n_series * (self.lags - 1), n_series))],
                    ]
                )
                shock = loadings @ np.linalg.cholesky(np.cov(factors, rowvar=False))
                irf = np.zeros((n_series, n_shocks, self.nhor), dtype=float)
                for h in range(self.nhor):
                    b_large = np.linalg.matrix_power(b_comp, h)
                    irf[:, :, h] = b_large[:n_series, :n_series] @ shock
                saved_irf.append(irf)

                u = (y_target - x @ beta_mat - factors @ loadings.T).T.reshape(-1)
                kron_term = np.kron(np.eye(t_obs), np.diag(1.0 / residual_variances))
                d_theta.append(c - t_obs / 2.0 * np.log(np.linalg.det(np.diag(residual_variances))) - 0.5 * (u @ kron_term @ u))

        beta_med = np.median(np.stack(saved_beta, axis=0), axis=0)
        sigma_med = np.median(np.stack(saved_sigma, axis=0), axis=0)
        load_med = np.median(np.stack(saved_loadings, axis=0), axis=0)
        factor_med = np.median(np.stack(saved_factors, axis=0), axis=0)
        irf_draws = np.stack(saved_irf, axis=0)
        irf_lower = np.quantile(irf_draws, 0.16, axis=0)
        irf_median = np.quantile(irf_draws, 0.5, axis=0)
        irf_upper = np.quantile(irf_draws, 0.84, axis=0)

        residual_diag = np.diag(np.diag(sigma_med))
        u = (y_target - x @ beta_med - factor_med @ load_med.T).T.reshape(-1)
        d_theta_bar = c - t_obs / 2.0 * np.log(np.linalg.det(residual_diag)) - 0.5 * (u @ np.kron(np.eye(t_obs), np.linalg.inv(residual_diag)) @ u)
        dic = -4.0 * np.mean(np.array(d_theta)) + 2.0 * d_theta_bar

        return StructuralBVARFitResult(
            beta=beta_med,
            sigma=sigma_med,
            loadings=load_med,
            factors=factor_med,
            irf_median=irf_median,
            irf_lower=irf_lower,
            irf_upper=irf_upper,
            dic=float(dic),
        )
