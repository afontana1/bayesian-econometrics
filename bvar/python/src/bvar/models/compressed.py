"""Compressed VAR models inspired by the BCVAR MATLAB package."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar.compression import make_projection
from bvar.interfaces import BayesianForecaster
from bvar.models.baselines import OLSVARFitResult, OLSVARModel
from bvar.utils import lag_matrix, standardize_columns


@dataclass(frozen=True)
class CompressedVARFitResult:
    """Stores the selected compressed VAR representation."""

    beta: np.ndarray
    sigma: np.ndarray
    companion: np.ndarray
    intercept_state: np.ndarray
    last_state_row: np.ndarray
    state_covariance: np.ndarray
    projection_matrices: list[np.ndarray]
    bic: float
    means: np.ndarray
    scales: np.ndarray


class CompressedTriangularVARModel(BayesianForecaster):
    """Conjugate compressed triangular VAR with random projections."""

    def __init__(
        self,
        name: str = "BCTRVAR-CONJ",
        lags: int = 1,
        constant: bool = True,
        projection_type: int = 1,
        n_projections: int = 20,
        standardize: bool = True,
        apply_compression: int = 3,
        random_state: int | None = None,
    ):
        self.name = name
        self.lags = lags
        self.constant = constant
        self.projection_type = projection_type
        self.n_projections = n_projections
        self.standardize = standardize
        self.apply_compression = apply_compression
        self.random_state = random_state

    def fit(self, y: np.ndarray) -> CompressedVARFitResult:
        """Estimate the best compressed triangular VAR over random projection draws."""

        rng = np.random.default_rng(self.random_state)
        _, n_series = y.shape
        if self.lags < 1:
            raise ValueError("lags must be at least 1")
        n_coefficients = n_series * self.lags + int(self.constant)

        if self.standardize:
            y_working, means, scales = standardize_columns(y)
        else:
            y_working = y.copy()
            means = np.zeros(n_series, dtype=float)
            scales = np.ones(n_series, dtype=float)

        y_lag = lag_matrix(y_working, self.lags)[self.lags :, :]
        y_target = y_working[self.lags :, :]
        x = np.column_stack([np.ones(y_target.shape[0]), y_lag])
        x = x[:, 2 - int(self.constant) :]

        best: CompressedVARFitResult | None = None
        for _ in range(self.n_projections):
            beta_post = np.zeros((n_coefficients, n_series), dtype=float)
            sigma_diag = np.zeros(n_series, dtype=float)
            projection_matrices: list[np.ndarray] = []
            structural_coeffs = np.zeros((n_series, n_series), dtype=float)
            n_effective = 0

            for equation_index in range(n_series):
                unrestricted = []
                x_to_compress = x.copy()
                if self.apply_compression == 2 and self.constant:
                    unrestricted.append(x[:, [0]])
                    x_to_compress = x[:, 1:]
                elif self.apply_compression == 3:
                    unrestricted.append(x[:, [0]])
                    own_lag_column = int(self.constant) + equation_index
                    unrestricted.append(x[:, [own_lag_column]])
                    mask = np.ones(x.shape[1], dtype=bool)
                    mask[[0, own_lag_column]] = False
                    x_to_compress = x[:, mask]

                compressed_dim = max(1, int(round(5 * np.log(max(n_coefficients, 2)))))
                phi = make_projection(compressed_dim, x_to_compress.shape[1], self.projection_type, rng)
                projection_matrices.append(phi)
                compressed = x_to_compress @ phi.T
                rhs_parts = unrestricted + [compressed]
                if equation_index > 0:
                    rhs_parts.append(-y_target[:, :equation_index])
                x_eq = np.column_stack(rhs_parts)
                n_effective += x_eq.shape[1]

                prior_precision = np.eye(x_eq.shape[1]) / 0.5
                ols = np.linalg.lstsq(x_eq, y_target[:, equation_index], rcond=None)[0]
                post_precision = prior_precision + x_eq.T @ x_eq
                post_mean = np.linalg.solve(post_precision, x_eq.T @ y_target[:, equation_index])
                residuals = y_target[:, equation_index] - x_eq @ ols
                sse = residuals @ residuals
                sigma_diag[equation_index] = sse / y_target.shape[0]

                # Expand compressed coefficients back to the original lag space.
                expanded = np.zeros(n_coefficients, dtype=float)
                cursor = 0
                if self.apply_compression == 3:
                    expanded[0] = post_mean[cursor]
                    cursor += 1
                    expanded[1 + equation_index] = post_mean[cursor]
                    cursor += 1
                    mask = np.ones(n_coefficients, dtype=bool)
                    mask[[0, 1 + equation_index]] = False
                    expanded[mask] = phi.T @ post_mean[cursor : cursor + compressed_dim]
                    cursor += compressed_dim
                elif self.apply_compression == 2 and self.constant:
                    expanded[0] = post_mean[cursor]
                    cursor += 1
                    expanded[1:] = phi.T @ post_mean[cursor : cursor + compressed_dim]
                    cursor += compressed_dim
                else:
                    expanded[:] = phi.T @ post_mean[:compressed_dim]
                    cursor += compressed_dim

                if equation_index > 0:
                    structural_coeffs[equation_index, :equation_index] = post_mean[cursor:]

                beta_post[:, equation_index] = expanded

            acov = np.eye(n_series) + np.tril(structural_coeffs, k=-1)
            beta_red = np.linalg.solve(acov, beta_post.T).T
            sigma = np.linalg.solve(acov, np.diag(sigma_diag)) @ np.linalg.inv(acov.T)
            bic = float(np.log(np.linalg.det(sigma)) + (np.log(y_target.shape[0]) / y_target.shape[0]) * n_effective)

            top_block = beta_red[(1 if self.constant else 0) :, :].T
            if self.lags == 1:
                companion = top_block
            else:
                companion = np.block(
                    [
                        [top_block],
                        [np.eye(n_series * (self.lags - 1)), np.zeros((n_series * (self.lags - 1), n_series))],
                    ]
                )
            intercept_state = np.zeros(n_series * self.lags, dtype=float)
            if self.constant:
                intercept_state[:n_series] = beta_red[0, :]
            state_covariance = np.zeros((n_series * self.lags, n_series * self.lags), dtype=float)
            state_covariance[:n_series, :n_series] = sigma
            if self.lags == 1:
                last_state_row = y_working[-1, :]
            else:
                start = 1 if self.constant else 0
                stop = n_series * (self.lags - 1) + start
                last_state_row = np.concatenate([y_working[-1, :], x[-1, start:stop]])

            fit = CompressedVARFitResult(
                beta=beta_red,
                sigma=sigma,
                companion=companion,
                intercept_state=intercept_state,
                last_state_row=last_state_row,
                state_covariance=state_covariance,
                projection_matrices=projection_matrices,
                bic=bic,
                means=means,
                scales=scales,
            )
            if best is None or fit.bic < best.bic:
                best = fit

        assert best is not None
        return best

    def forecast(self, fitted_model: CompressedVARFitResult, horizon: int, ndraws: int) -> np.ndarray:
        """Forecast from the selected compressed VAR fit."""

        base_model = OLSVARModel(name=self.name, lags=self.lags)
        draws = base_model.forecast(
            OLSVARFitResult(
                beta=fitted_model.beta,
                sigma=fitted_model.sigma,
                companion=fitted_model.companion,
                intercept_state=fitted_model.intercept_state,
                last_state_row=fitted_model.last_state_row,
                state_covariance=fitted_model.state_covariance,
            ),
            horizon=horizon,
            ndraws=ndraws,
        )
        return fitted_model.means + fitted_model.scales * draws
