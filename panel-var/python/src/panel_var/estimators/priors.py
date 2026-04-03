from __future__ import annotations

"""Bayesian panel-VAR prior estimators translated from the MATLAB code base."""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..core.design import create_ksi, cross_sectional_restriction_indices
from ..core.linear_algebra import mvn_pdf, normal_pdf, stable_cholesky, stable_inverse, wishart_draw
from ..results import EstimationDiagnostics, EstimationResult
from .base import GibbsEstimatorSupport, PanelVARPreparedData


@dataclass(slots=True)
class OLSBaseline:
    """Convenience bundle of OLS quantities reused by prior estimators."""

    alpha_vec: np.ndarray
    alpha_mat: np.ndarray
    sigma_ols: np.ndarray


class PriorEstimatorBase(GibbsEstimatorSupport):
    """Common helper methods for MCMC-style prior estimators."""

    def _ols_baseline(self, data: PanelVARPreparedData) -> OLSBaseline:
        alpha_vec = stable_inverse(data.x.T @ data.x) @ (data.x.T @ data.y_vec)
        alpha_mat = stable_inverse(data.x_original.T @ data.x_original) @ (data.x_original.T @ data.y_matrix)
        sse = (data.y_matrix - data.x_original @ alpha_mat).T @ (data.y_matrix - data.x_original @ alpha_mat)
        sigma_ols = sse / (data.t - (data.coefficients_per_equation - 1))
        return OLSBaseline(alpha_vec=alpha_vec, alpha_mat=alpha_mat, sigma_ols=sigma_ols)

    def _result(
        self,
        draws: np.ndarray,
        sigma_draws: np.ndarray,
        sigma_ols: np.ndarray,
        name: str,
        diagnostics: dict[str, float | int | str] | None = None,
    ) -> EstimationResult:
        return EstimationResult(
            coefficient_draws=draws,
            sigma_draws=sigma_draws,
            posterior_mean=draws.mean(axis=0),
            sigma_ols=sigma_ols,
            diagnostics=EstimationDiagnostics(metadata={"estimator": name, **(diagnostics or {})}),
        )


class BFCSPriorEstimator(PriorEstimatorBase):
    """Bayesian factor, clustering, and selection prior.

    This estimator uses a reduced latent-state representation through a KSI
    loading matrix and binary inclusion indicators over the full coefficient
    vector.
    """

    def fit(self, y: np.ndarray) -> EstimationResult:
        """Run the BFCS Gibbs sampler and return retained posterior draws."""
        data = self.prepare(y)
        baseline = self._ols_baseline(data)
        ksi_all, k_state = create_ksi(self.spec.n_cross_sections, self.spec.n_variables_per_section, data.n_coefficients)
        gamma = np.ones(data.n_coefficients)
        sigma = baseline.sigma_ols.copy()
        alpha_draws = np.zeros((self.sampling.saved_draws, data.n_coefficients))
        sigma_draws = np.zeros((self.sampling.saved_draws, data.dimension, data.dimension))
        y_t = data.y_matrix

        for irep in range(self.sampling.total_draws):
            x_sx = np.zeros((k_state, k_state))
            x_sy = np.zeros(k_state)
            gamma_matrix = np.diag(gamma)
            for i in range(data.t):
                xtemp = data.x_t[i * data.dimension : (i + 1) * data.dimension, :]
                xtemp2 = xtemp @ (gamma_matrix @ ksi_all)
                denom = (np.eye(data.dimension) + xtemp @ xtemp.T) @ sigma
                xtil = xtemp2.T @ stable_inverse(denom)
                x_sx += xtil @ xtemp2
                x_sy += xtil @ y_t[i, :]
            theta_var = stable_inverse(0.5 * np.eye(k_state) + x_sx)
            theta_mean = theta_var @ x_sy
            theta = theta_mean + stable_cholesky(theta_var).T @ self.rng.standard_normal(k_state)
            alpha = gamma_matrix @ (ksi_all @ theta)

            u_i1 = normal_pdf(alpha, 0.0, np.sqrt(1e-7)) * 0.5
            u_i2 = normal_pdf(alpha, 0.0, 2.0) * 0.5
            gst = u_i2 / (u_i1 + u_i2 + 1e-12)
            gamma = (self.rng.random(data.n_coefficients) < gst).astype(float)

            if irep >= self.sampling.burn_in:
                pos = irep - self.sampling.burn_in
                alpha_draws[pos, :] = alpha
                sigma_draws[pos, :, :] = sigma

        return self._result(alpha_draws, sigma_draws, baseline.sigma_ols, "BFCS")


class BMSPriorEstimator(PriorEstimatorBase):
    """Bayesian mixture shrinkage prior using a clustered mixture representation."""

    def fit(self, y: np.ndarray) -> EstimationResult:
        """Run the BMS sampler with latent cluster assignments and Wishart covariance updates."""
        data = self.prepare(y)
        baseline = self._ols_baseline(data)
        alpha_draws = np.zeros((self.sampling.saved_draws, data.n_coefficients))
        sigma_draws = np.zeros((self.sampling.saved_draws, data.dimension, data.dimension))
        clus = self.rng.permutation(3) + 1
        p_star = int(clus.max())
        miu = np.zeros(data.n_coefficients)
        lambda_diag = np.ones(data.n_coefficients)
        i_lambda = 4.0 * np.eye(data.n_coefficients)
        sigma = baseline.sigma_ols.copy()
        x_star = data.x.T @ np.kron(stable_inverse(sigma), np.eye(data.t))
        x_sy = x_star @ data.y_vec
        x_sx = x_star @ data.x

        for irep in range(self.sampling.total_draws):
            alpha_var = stable_inverse(i_lambda + x_sx)
            alpha_mean = alpha_var @ (x_sy + i_lambda @ miu)
            alpha = alpha_mean + stable_cholesky(alpha_var).T @ self.rng.standard_normal(data.n_coefficients)
            alpha_mat = alpha.reshape(data.coefficients_per_equation, data.dimension, order="F")

            m = np.zeros(p_star, dtype=int)
            miu_bar = np.zeros(p_star)
            lambda_bar = np.zeros(p_star)
            v = np.zeros(p_star)
            pi = np.zeros(p_star)
            for kk in range(1, p_star + 1):
                mask = clus == kk
                m[kk - 1] = int(mask.sum())
                if kk == 1:
                    miu_bar[kk - 1] = 0.0
                    lambda_bar[kk - 1] = 1e10 if m[kk - 1] != 0 else self.rng.gamma(shape=100.0, scale=10.0)
                    v[kk - 1] = self.rng.beta(m[kk - 1] + 10, data.n_coefficients - m[:kk].sum() + 1)
                    pi[kk - 1] = v[kk - 1]
                else:
                    if m[kk - 1] != 0:
                        v_miu = 1.0 / (1 / 4.0 + np.sum(1.0 / lambda_diag[mask]))
                        e_miu = v_miu * np.sum(alpha[mask] / lambda_diag[mask])
                        miu_bar[kk - 1] = self.rng.normal(e_miu, np.sqrt(v_miu))
                        rate = np.sum((alpha[mask] - miu[mask]) ** 2) / 2 + 1
                        lambda_bar[kk - 1] = self.rng.gamma(shape=m[kk - 1] / 2 + 2, scale=1 / rate)
                    else:
                        miu_bar[kk - 1] = self.rng.normal(0.0, 2.0)
                        lambda_bar[kk - 1] = self.rng.gamma(shape=2.0, scale=1.0)
                    v[kk - 1] = self.rng.beta(m[kk - 1] + 1, data.n_coefficients - m[:kk].sum() + 1)
                    pi[kk - 1] = np.prod(1.0 - pi[: kk - 1]) * v[kk - 1]
            pi = pi / pi.sum()

            q = np.column_stack(
                [pi[col] * stats.norm.pdf(alpha, loc=miu_bar[col], scale=max(lambda_diag[col], 1e-8)) for col in range(p_star)]
            )
            q = (q + 1e-10) / (q.sum(axis=1, keepdims=True) + 1e-12)
            u = self.rng.random(data.n_coefficients)[:, None]
            clus = p_star - np.sum(u < np.cumsum(q, axis=1), axis=1) + 1
            miu = miu_bar[clus - 1]
            i_lambda = np.diag(lambda_bar[clus - 1])

            sse = (data.y_matrix - data.x_original @ alpha_mat).T @ (data.y_matrix - data.x_original @ alpha_mat)
            sigma_inv = wishart_draw(sse + np.eye(data.dimension), data.t, self.rng)
            sigma = stable_inverse(sigma_inv)

            if irep >= self.sampling.burn_in:
                pos = irep - self.sampling.burn_in
                alpha_draws[pos, :] = alpha
                sigma_draws[pos, :, :] = sigma

        return self._result(alpha_draws, sigma_draws, baseline.sigma_ols, "BMS")


class CCPriorEstimator(PriorEstimatorBase):
    """Canova-Ciccarelli style structured-factor prior estimator."""

    def fit(self, y: np.ndarray) -> EstimationResult:
        """Draw latent state coefficients under the CC low-dimensional loading structure."""
        data = self.prepare(y)
        baseline = self._ols_baseline(data)
        ksi_all, k_state = create_ksi(self.spec.n_cross_sections, self.spec.n_variables_per_section, data.n_coefficients)
        sigma = baseline.sigma_ols.copy()
        alpha_draws = np.zeros((self.sampling.saved_draws, data.n_coefficients))
        sigma_draws = np.zeros((self.sampling.saved_draws, data.dimension, data.dimension))
        x_sx = np.zeros((k_state, k_state))
        x_sy = np.zeros(k_state)

        for i in range(data.t):
            xtemp = data.x_t[i * data.dimension : (i + 1) * data.dimension, :]
            xtemp2 = xtemp @ ksi_all
            xtil = xtemp2.T @ stable_inverse((np.eye(data.dimension) + xtemp @ xtemp.T) @ sigma)
            x_sx += xtil @ xtemp2
            x_sy += xtil @ data.y_matrix[i, :]
        theta_var = stable_inverse(0.25 * np.eye(k_state) + x_sx)
        theta_mean = theta_var @ x_sy

        for irep in range(self.sampling.total_draws):
            theta = theta_mean + stable_cholesky(theta_var).T @ self.rng.standard_normal(k_state)
            alpha = ksi_all @ theta
            if irep >= self.sampling.burn_in:
                pos = irep - self.sampling.burn_in
                alpha_draws[pos, :] = alpha
                sigma_draws[pos, :, :] = sigma

        return self._result(alpha_draws, sigma_draws, baseline.sigma_ols, "CC")


class SSVSPriorEstimator(PriorEstimatorBase):
    """Stochastic search variable selection prior over individual coefficients."""

    def fit(self, y: np.ndarray) -> EstimationResult:
        """Run the SSVS Gibbs sampler with coefficient-wise inclusion probabilities."""
        data = self.prepare(y)
        baseline = self._ols_baseline(data)
        alpha_draws = np.zeros((self.sampling.saved_draws, data.n_coefficients))
        sigma_draws = np.zeros((self.sampling.saved_draws, data.dimension, data.dimension))
        gamma = np.ones(data.n_coefficients)
        sigma = baseline.sigma_ols.copy()
        psi_xx = np.kron(stable_inverse(sigma), data.x_original.T @ data.x_original)
        ppa = psi_xx @ baseline.alpha_vec
        tau_0 = 0.001
        tau_1 = 4.0

        for irep in range(self.sampling.total_draws):
            h_i = np.where(gamma == 0, (1 / tau_0) ** 2, (1 / tau_1) ** 2)
            delta_alpha = stable_inverse(psi_xx + np.diag(h_i))
            miu_alpha = delta_alpha @ ppa
            alpha = miu_alpha + stable_cholesky(delta_alpha).T @ self.rng.standard_normal(data.n_coefficients)
            alpha_mat = alpha.reshape(data.coefficients_per_equation, data.dimension, order="F")

            u_i1 = normal_pdf(alpha, 0.0, tau_0) * 0.5
            u_i2 = normal_pdf(alpha, 0.0, tau_1) * 0.5
            gst = u_i2 / (u_i1 + u_i2 + 1e-12)
            gamma = (self.rng.random(data.n_coefficients) < gst).astype(float)

            sse = (data.y_matrix - data.x_original @ alpha_mat).T @ (data.y_matrix - data.x_original @ alpha_mat)
            sigma_inv = wishart_draw(sse + np.eye(data.dimension), data.t, self.rng)
            sigma = stable_inverse(sigma_inv)

            if irep >= self.sampling.burn_in:
                pos = irep - self.sampling.burn_in
                alpha_draws[pos, :] = alpha
                sigma_draws[pos, :, :] = sigma

        return self._result(alpha_draws, sigma_draws, baseline.sigma_ols, "SSVS")


class SSSSPriorEstimator(PriorEstimatorBase):
    """Structured stochastic search prior over dynamic and cross-sectional restrictions."""

    def fit(self, y: np.ndarray) -> EstimationResult:
        """Run the SSSS sampler over dynamic interdependence and homogeneity restrictions."""
        data = self.prepare(y)
        baseline = self._ols_baseline(data)
        alpha_draws = np.zeros((self.sampling.saved_draws, data.n_coefficients))
        sigma_draws = np.zeros((self.sampling.saved_draws, data.dimension, data.dimension))
        index_restr_di, index_restr_cs, _ = cross_sectional_restriction_indices(
            self.spec.n_cross_sections,
            self.spec.n_variables_per_section,
        )
        gamma_di = np.ones(index_restr_di.shape[2])
        gamma_cs = np.ones(len(index_restr_cs))
        gamma2 = [np.eye(data.n_coefficients) for _ in index_restr_cs]
        gamma_matrix = np.eye(data.n_coefficients)
        sigma = baseline.sigma_ols.copy()
        psi_xx = np.kron(stable_inverse(sigma), data.x_original.T @ data.x_original)
        ppa = psi_xx @ baseline.alpha_vec
        tau_0 = 0.01
        tau_1 = 4.0
        ksi_0 = 0.01
        ksi_1 = 4.0

        for irep in range(self.sampling.total_draws):
            h_i = np.full(data.n_coefficients, (1 / tau_1) ** 2)
            for kk in range(index_restr_di.shape[2]):
                ind = index_restr_di[:, :, kk].T.reshape(-1)
                h_i[ind] = (1 / tau_0) ** 2 if gamma_di[kk] == 0 else (1 / tau_1) ** 2
            delta_alpha = stable_inverse(psi_xx + np.diag(h_i))
            miu_alpha = delta_alpha @ ppa
            alpha = miu_alpha + stable_cholesky(delta_alpha).T @ self.rng.standard_normal(data.n_coefficients)
            alpha = gamma_matrix @ alpha

            for kk in range(index_restr_di.shape[2]):
                ind = index_restr_di[:, :, kk].T.reshape(-1)
                u_i1 = mvn_pdf(alpha[ind], np.zeros(ind.shape[0]), tau_0 * np.eye(ind.shape[0])) * 0.5
                u_i2 = mvn_pdf(alpha[ind], np.zeros(ind.shape[0]), tau_1 * np.eye(ind.shape[0])) * 0.5
                gst = u_i2 / (u_i1 + u_i2 + 1e-12)
                gamma_di[kk] = float(self.rng.random() < gst)

            for kk, ind in enumerate(index_restr_cs):
                u_i1 = mvn_pdf(alpha[ind[:, 0]], alpha[ind[:, 1]], ksi_0 * np.eye(ind.shape[0])) * 0.5
                u_i2 = mvn_pdf(alpha[ind[:, 0]], alpha[ind[:, 1]], ksi_1 * np.eye(ind.shape[0])) * 0.5
                gst = u_i2 / (u_i1 + u_i2 + 1e-12)
                gamma_cs[kk] = float(self.rng.random() < gst)
                if gamma_cs[kk] == 0:
                    for row in ind:
                        gamma2[kk][row[0], row[0]] = 0.0
                        gamma2[kk][row[1], row[1]] = 1.0
                        gamma2[kk][row[0], row[1]] = 1.0
                else:
                    for row in ind:
                        gamma2[kk][row[0], row[0]] = 1.0
                        gamma2[kk][row[1], row[1]] = 1.0
                        gamma2[kk][row[0], row[1]] = 0.0
                gamma_matrix = np.eye(data.n_coefficients)
                for g in gamma2:
                    gamma_matrix = gamma_matrix @ g

            if irep >= self.sampling.burn_in:
                pos = irep - self.sampling.burn_in
                alpha_draws[pos, :] = alpha
                sigma_draws[pos, :, :] = sigma

        return self._result(alpha_draws, sigma_draws, baseline.sigma_ols, "SSSS")
