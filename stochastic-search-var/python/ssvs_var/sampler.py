"""Core Gibbs sampler for Bayesian SSVS VAR models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import RegressionPriorConfig, SamplerConfig, SSVSPriorConfig, normalize_unrestricted_indices
from .results import SSVSResult
from .utils import (
    bernoulli_draw,
    build_restriction_mask,
    build_var_design_matrix,
    sample_normal,
    unvectorize_columns,
    vectorize_columns,
)


@dataclass(frozen=True)
class _ModelDimensions:
    """Internal dimensions derived from the regression problem."""

    time_points: int
    equation_count: int
    regressor_count: int
    coefficient_count: int
    restricted_count: int


class BayesianSSVSVAR:
    """Bayesian VAR with stochastic search variable selection."""

    def __init__(
        self,
        lags: int = 1,
        include_constant: bool = False,
        regression_prior: RegressionPriorConfig | None = None,
        ssvs_prior: SSVSPriorConfig | None = None,
        sampler_config: SamplerConfig | None = None,
    ) -> None:
        self.lags = lags
        self.include_constant = include_constant
        self.regression_prior = regression_prior or RegressionPriorConfig()
        self.ssvs_prior = ssvs_prior or SSVSPriorConfig()
        self.sampler_config = sampler_config or SamplerConfig()

        if self.lags <= 0:
            raise ValueError("lags must be strictly positive.")

        unrestricted = normalize_unrestricted_indices(self.regression_prior.unrestricted_regressor_indices)
        object.__setattr__(
            self,
            "regression_prior",
            RegressionPriorConfig(
                restricted_mean=self.regression_prior.restricted_mean,
                unrestricted_mean=self.regression_prior.unrestricted_mean,
                unrestricted_variance=self.regression_prior.unrestricted_variance,
                unrestricted_regressor_indices=unrestricted,
            ),
        )

    def fit(
        self,
        data: np.ndarray,
        exogenous: np.ndarray | None = None,
        verbose: bool = False,
    ) -> SSVSResult:
        """Fit the SSVS VAR model to a data matrix."""

        design = build_var_design_matrix(
            data=np.asarray(data, dtype=float),
            lags=self.lags,
            include_constant=self.include_constant,
            exogenous=exogenous,
        )

        y = design.response
        x = design.predictors
        time_points, equation_count = y.shape
        regressor_count = x.shape[1]
        coefficient_count = regressor_count * equation_count

        restriction_mask = build_restriction_mask(
            regressor_count=regressor_count,
            equation_count=equation_count,
            unrestricted_regressor_indices=self.regression_prior.unrestricted_regressor_indices,
        )
        restricted_index_mask = restriction_mask.reshape(-1, order="F")
        restricted_indices = np.flatnonzero(restricted_index_mask)
        unrestricted_indices = np.flatnonzero(~restricted_index_mask)
        dimensions = _ModelDimensions(
            time_points=time_points,
            equation_count=equation_count,
            regressor_count=regressor_count,
            coefficient_count=coefficient_count,
            restricted_count=restricted_indices.size,
        )

        rng = np.random.default_rng(self.sampler_config.random_seed)
        alpha_ols = np.linalg.solve(x.T @ x, x.T @ y)
        alpha_ols_vec = vectorize_columns(alpha_ols)
        sse = (y - x @ alpha_ols).T @ (y - x @ alpha_ols)

        gamma_state = np.ones(dimensions.restricted_count, dtype=int)
        omega_state = [np.ones(column, dtype=int) for column in range(1, equation_count)]
        eta_state = [np.zeros(column, dtype=float) for column in range(1, equation_count)]
        psi_diag_sq = np.ones(equation_count, dtype=float)

        storage = self._allocate_storage(dimensions)
        prior_mean_full = self._build_prior_mean_vector(dimensions, unrestricted_indices, restricted_indices)

        for iteration in range(1, self.sampler_config.total_iterations + 1):
            if verbose and iteration % self.sampler_config.progress_interval == 0:
                print(f"Completed iteration {iteration}/{self.sampler_config.total_iterations}")

            s_blocks = [sse[:i, :i] for i in range(1, equation_count + 1)]
            s_vectors = [sse[:column, column] for column in range(1, equation_count)]
            drd_blocks = self._build_covariance_prior_blocks(omega_state)

            psi_diag_sq = self._draw_psi_diagonal(
                sse=sse,
                s_blocks=s_blocks,
                s_vectors=s_vectors,
                drd_blocks=drd_blocks,
                time_points=time_points,
                rng=rng,
            )
            eta_state = self._draw_eta(
                psi_diag_sq=psi_diag_sq,
                s_blocks=s_blocks,
                s_vectors=s_vectors,
                drd_blocks=drd_blocks,
                rng=rng,
            )
            omega_state, omega_vector = self._draw_omega(eta_state=eta_state, rng=rng)
            psi_matrix = self._build_psi_matrix(psi_diag_sq=psi_diag_sq, eta_state=eta_state)

            alpha_vector, alpha_matrix = self._draw_alpha(
                x=x,
                alpha_ols_vec=alpha_ols_vec,
                psi_matrix=psi_matrix,
                dimensions=dimensions,
                gamma_state=gamma_state,
                unrestricted_indices=unrestricted_indices,
                restricted_indices=restricted_indices,
                prior_mean_full=prior_mean_full,
                rng=rng,
            )

            gamma_state = self._draw_gamma(alpha_vector=alpha_vector, restricted_indices=restricted_indices, rng=rng)
            sse = (y - x @ alpha_matrix).T @ (y - x @ alpha_matrix)

            if iteration > self.sampler_config.nburn:
                storage_index = iteration - self.sampler_config.nburn - 1
                storage["coefficient_draws"][:, storage_index] = alpha_vector
                storage["covariance_diag_draws"][:, storage_index] = psi_diag_sq
                storage["gamma_draws"][:, storage_index] = gamma_state
                storage["omega_draws"][:, storage_index] = omega_vector
                storage["psi_matrix_draws"][:, :, storage_index] = psi_matrix
                storage["coefficient_matrix_draws"][:, :, storage_index] = alpha_matrix

        return self._build_result(
            storage=storage,
            restriction_mask=restriction_mask,
            regressor_labels=design.regressor_labels,
            equation_count=equation_count,
        )

    def _allocate_storage(self, dimensions: _ModelDimensions) -> dict[str, np.ndarray]:
        """Allocate posterior draw arrays."""

        nsave = self.sampler_config.nsave
        return {
            "coefficient_draws": np.zeros((dimensions.coefficient_count, nsave), dtype=float),
            "covariance_diag_draws": np.zeros((dimensions.equation_count, nsave), dtype=float),
            "gamma_draws": np.zeros((dimensions.restricted_count, nsave), dtype=float),
            "omega_draws": np.zeros((dimensions.equation_count * (dimensions.equation_count - 1) // 2, nsave), dtype=float),
            "psi_matrix_draws": np.zeros((dimensions.equation_count, dimensions.equation_count, nsave), dtype=float),
            "coefficient_matrix_draws": np.zeros((dimensions.regressor_count, dimensions.equation_count, nsave), dtype=float),
        }

    def _build_prior_mean_vector(
        self,
        dimensions: _ModelDimensions,
        unrestricted_indices: np.ndarray,
        restricted_indices: np.ndarray,
    ) -> np.ndarray:
        """Construct the full prior mean vector in MATLAB-compatible ordering."""

        prior_mean = np.zeros(dimensions.coefficient_count, dtype=float)
        prior_mean[restricted_indices] = self.regression_prior.restricted_mean
        prior_mean[unrestricted_indices] = self.regression_prior.unrestricted_mean
        return prior_mean

    def _build_covariance_prior_blocks(self, omega_state: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Build block covariance matrices for the `eta` prior."""

        blocks: list[np.ndarray] = []
        for indicators in omega_state:
            scale = np.where(indicators == 1, self.ssvs_prior.kappa1, self.ssvs_prior.kappa0)
            blocks.append(np.diag(scale**2))
        return blocks

    def _draw_psi_diagonal(
        self,
        sse: np.ndarray,
        s_blocks: Sequence[np.ndarray],
        s_vectors: Sequence[np.ndarray],
        drd_blocks: Sequence[np.ndarray],
        time_points: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw diagonal precision terms conditional on the current state."""

        draws = np.zeros(sse.shape[0], dtype=float)
        for equation in range(sse.shape[0]):
            if equation == 0:
                rate = self.ssvs_prior.psi_rate + 0.5 * sse[equation, equation]
            else:
                s_vector = s_vectors[equation - 1]
                s_block = s_blocks[equation - 1]
                drd = drd_blocks[equation - 1]
                posterior_term = s_vector.T @ np.linalg.solve(s_block + np.linalg.inv(drd), s_vector)
                rate = self.ssvs_prior.psi_rate + 0.5 * (sse[equation, equation] - posterior_term)
            shape = self.ssvs_prior.psi_shape + 0.5 * time_points
            draws[equation] = rng.gamma(shape=shape, scale=1.0 / rate)
        return draws

    def _draw_eta(
        self,
        psi_diag_sq: np.ndarray,
        s_blocks: Sequence[np.ndarray],
        s_vectors: Sequence[np.ndarray],
        drd_blocks: Sequence[np.ndarray],
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Draw upper triangular covariance terms conditional on `psi`."""

        draws: list[np.ndarray] = []
        for column in range(1, len(psi_diag_sq)):
            s_vector = s_vectors[column - 1]
            s_block = s_blocks[column - 1]
            drd = drd_blocks[column - 1]
            covariance = np.linalg.inv(s_block + np.linalg.inv(drd))
            mean = -np.sqrt(psi_diag_sq[column]) * np.linalg.solve(s_block + np.linalg.inv(drd), s_vector)
            draws.append(sample_normal(mean=mean, covariance=covariance, rng=rng))
        return draws

    def _draw_omega(
        self,
        eta_state: Sequence[np.ndarray],
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Draw covariance inclusion indicators."""

        omega_draws: list[np.ndarray] = []
        omega_vector_parts: list[np.ndarray] = []
        for eta_column in eta_state:
            indicators = np.zeros_like(eta_column, dtype=int)
            for index, eta_value in enumerate(eta_column):
                tight = (1.0 / self.ssvs_prior.kappa0) * np.exp(
                    -0.5 * (eta_value / self.ssvs_prior.kappa0) ** 2
                ) * self.ssvs_prior.q_inclusion
                loose = (1.0 / self.ssvs_prior.kappa1) * np.exp(
                    -0.5 * (eta_value / self.ssvs_prior.kappa1) ** 2
                ) * (1.0 - self.ssvs_prior.q_inclusion)
                probability = tight / (tight + loose)
                indicators[index] = bernoulli_draw(probability, rng)
            omega_draws.append(indicators)
            omega_vector_parts.append(indicators)
        return omega_draws, np.concatenate(omega_vector_parts) if omega_vector_parts else np.empty(0, dtype=int)

    def _build_psi_matrix(self, psi_diag_sq: np.ndarray, eta_state: Sequence[np.ndarray]) -> np.ndarray:
        """Assemble the triangular `PSI` matrix from diagonal and off-diagonal draws."""

        equation_count = psi_diag_sq.size
        psi_matrix = np.zeros((equation_count, equation_count), dtype=float)
        np.fill_diagonal(psi_matrix, np.sqrt(psi_diag_sq))
        for column, eta_column in enumerate(eta_state, start=1):
            psi_matrix[:column, column] = eta_column
        return psi_matrix

    def _draw_alpha(
        self,
        x: np.ndarray,
        alpha_ols_vec: np.ndarray,
        psi_matrix: np.ndarray,
        dimensions: _ModelDimensions,
        gamma_state: np.ndarray,
        unrestricted_indices: np.ndarray,
        restricted_indices: np.ndarray,
        prior_mean_full: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw stacked VAR coefficients from the conditional Normal posterior."""

        prior_variance = np.zeros(dimensions.coefficient_count, dtype=float)
        prior_variance[unrestricted_indices] = self.regression_prior.unrestricted_variance
        restricted_scale = np.where(gamma_state == 1, self.ssvs_prior.tau1, self.ssvs_prior.tau0)
        prior_variance[restricted_indices] = restricted_scale**2

        prior_precision = np.diag(1.0 / prior_variance)
        psi_xx = np.kron(psi_matrix @ psi_matrix.T, x.T @ x)
        posterior_precision = psi_xx + prior_precision
        posterior_covariance = np.linalg.inv(posterior_precision)
        posterior_mean = posterior_covariance @ (psi_xx @ alpha_ols_vec + prior_precision @ prior_mean_full)
        alpha_vector = sample_normal(mean=posterior_mean, covariance=posterior_covariance, rng=rng)
        alpha_matrix = unvectorize_columns(alpha_vector, dimensions.regressor_count, dimensions.equation_count)
        return alpha_vector, alpha_matrix

    def _draw_gamma(
        self,
        alpha_vector: np.ndarray,
        restricted_indices: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw coefficient inclusion indicators."""

        restricted_alpha = alpha_vector[restricted_indices]
        gamma = np.zeros(restricted_indices.size, dtype=int)
        for index, value in enumerate(restricted_alpha):
            tight = (1.0 / self.ssvs_prior.tau0) * np.exp(-0.5 * (value / self.ssvs_prior.tau0) ** 2) * self.ssvs_prior.p_inclusion
            loose = (1.0 / self.ssvs_prior.tau1) * np.exp(-0.5 * (value / self.ssvs_prior.tau1) ** 2) * (
                1.0 - self.ssvs_prior.p_inclusion
            )
            probability = tight / (tight + loose)
            gamma[index] = bernoulli_draw(probability, rng)
        return gamma

    def _build_result(
        self,
        storage: dict[str, np.ndarray],
        restriction_mask: np.ndarray,
        regressor_labels: tuple[str, ...],
        equation_count: int,
    ) -> SSVSResult:
        """Apply thinning and build the final result object."""

        thin_index = np.arange(0, self.sampler_config.nsave, self.sampler_config.thin)
        coefficient_draws = storage["coefficient_draws"][:, thin_index]
        covariance_diag_draws = storage["covariance_diag_draws"][:, thin_index]
        gamma_draws = storage["gamma_draws"][:, thin_index]
        omega_draws = storage["omega_draws"][:, thin_index]
        psi_matrix_draws = storage["psi_matrix_draws"][:, :, thin_index]
        coefficient_matrix_draws = storage["coefficient_matrix_draws"][:, :, thin_index]

        posterior_mean_coefficients = np.mean(coefficient_matrix_draws, axis=2)
        posterior_mean_psi = np.mean(psi_matrix_draws, axis=2)

        gamma_probabilities = np.full(restriction_mask.shape, np.nan, dtype=float)
        gamma_probabilities_vector = gamma_probabilities.reshape(-1, order="F")
        gamma_probabilities_vector[restriction_mask.reshape(-1, order="F")] = np.mean(gamma_draws, axis=1)
        gamma_probabilities = gamma_probabilities_vector.reshape(restriction_mask.shape, order="F")

        omega_probabilities = np.zeros((equation_count, equation_count), dtype=float)
        if omega_draws.size:
            omega_mean = np.mean(omega_draws, axis=1)
            cursor = 0
            for column in range(1, equation_count):
                length = column
                omega_probabilities[:length, column] = omega_mean[cursor : cursor + length]
                cursor += length

        return SSVSResult(
            coefficient_draws=coefficient_draws,
            covariance_diag_draws=covariance_diag_draws,
            gamma_draws=gamma_draws,
            omega_draws=omega_draws,
            psi_matrix_draws=psi_matrix_draws,
            coefficient_matrix_draws=coefficient_matrix_draws,
            posterior_mean_coefficients=posterior_mean_coefficients,
            posterior_mean_psi=posterior_mean_psi,
            gamma_probabilities=gamma_probabilities,
            omega_probabilities=omega_probabilities,
            regressor_labels=regressor_labels,
        )
