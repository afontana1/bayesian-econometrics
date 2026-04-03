"""Inference engines that implement the adaptive shrinkage logic."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm


def _multivariate_student_logpdf(x: np.ndarray, loc: np.ndarray, scale: np.ndarray, df: float) -> float:
    """Evaluate a multivariate Student-t log density."""

    dimension = x.shape[0]
    diff = x - loc
    sign, logdet = np.linalg.slogdet(scale)
    if sign <= 0:
        raise np.linalg.LinAlgError("Scale matrix must be positive definite.")
    mahal = diff @ np.linalg.solve(scale, diff)
    return (
        gammaln((df + dimension) / 2.0)
        - gammaln(df / 2.0)
        - 0.5 * (dimension * np.log(df * np.pi) + logdet)
        - ((df + dimension) / 2.0) * np.log1p(mahal / df)
    )


@dataclass(frozen=True)
class AnalyticalPosterior:
    """Posterior moments for one coefficient update."""

    mean: float
    variance: float
    sigma2: float
    shrinkage_weight: float


class AnalyticalShrinkageCase:
    """Port of the MATLAB ``Case1_analytical`` function."""

    def solve(
        self,
        y_tilde: np.ndarray,
        x_tilde: np.ndarray,
        y_star: float,
        alpha: float,
        x_new: np.ndarray,
        a: float,
        b: float,
        m_bj: float,
        v_bj: float,
        m_bmj_grid: np.ndarray,
        v_bmj_grid: list[np.ndarray],
        lambda_value: float | None,
        prior_code: int,
        hyperprior_mode: int,
        a_prior: float,
        b_prior: float,
    ) -> AnalyticalPosterior:
        """Estimate one rotated-regression coefficient under adaptive shrinkage."""

        if lambda_value is None:
            lambda_value = 0.1 if prior_code == 2 else 1.0

        if m_bmj_grid.shape[1] > 1:
            log_marginal_likelihoods = []
            for idx in range(m_bmj_grid.shape[1]):
                cov_mat = (b / a) * (np.eye(y_tilde.shape[0]) + x_tilde @ v_bmj_grid[idx] @ x_tilde.T)
                log_marginal_likelihoods.append(
                    _multivariate_student_logpdf(
                        y_tilde - x_tilde @ m_bmj_grid[:, idx],
                        np.zeros_like(y_tilde),
                        cov_mat,
                        2.0 * a,
                    )
                )
            selected = int(np.argmax(log_marginal_likelihoods))
            m_bmj = m_bmj_grid[:, selected]
            v_bmj = v_bmj_grid[selected]
        else:
            m_bmj = m_bmj_grid[:, 0]
            v_bmj = v_bmj_grid[0]

        inv_v_prior = np.linalg.inv(v_bmj)
        v_bar_inv = inv_v_prior + x_tilde.T @ x_tilde
        v_bar = np.linalg.inv(v_bar_inv)
        mu_bar = v_bar @ (inv_v_prior @ m_bmj + x_tilde.T @ y_tilde)
        mu = float(x_new @ mu_bar)

        a_bar = a + (y_tilde.shape[0] / 2.0)
        b_bar = b + 0.5 * (y_tilde @ y_tilde + m_bmj @ inv_v_prior @ m_bmj - mu_bar @ v_bar_inv @ mu_bar)
        sigma2 = b_bar / a_bar
        tau2 = sigma2 * (1.0 + x_new @ v_bar @ x_new)

        shrinkage_weight = 1.0
        if prior_code == 2:
            m_1 = alpha * m_bj + mu
            v_1 = alpha * alpha * v_bj + tau2
            l_1 = norm.pdf(y_star, loc=m_1, scale=np.sqrt(v_1))
            l_0 = norm.pdf(y_star, loc=mu, scale=np.sqrt(tau2))
            shrinkage_weight = lambda_value * l_1 / (((1.0 - lambda_value) * l_0) + lambda_value * l_1)
        elif prior_code == 3:
            i_x2 = 1.0 / (alpha * alpha)
            b_ols = (y_star - mu) / alpha
            v2 = tau2 * i_x2
            v = np.sqrt(v2)
            mu_minus = b_ols + lambda_value * (1.0 / np.sqrt(tau2)) * v2
            mu_plus = b_ols - lambda_value * (1.0 / np.sqrt(tau2)) * v2
            log_weight_minus = np.log(norm.pdf(0.0, loc=mu_minus, scale=v) + 1e-20) + np.log(norm.cdf(-mu_minus / v) + 1e-20)
            log_weight_plus = np.log(norm.pdf(0.0, loc=mu_plus, scale=v) + 1e-20) + np.log(norm.cdf(mu_plus / v) + 1e-20)
            shrinkage_weight = 1.0 / (1.0 + exp(log_weight_plus - log_weight_minus))
        elif prior_code == 4:
            shrinkage_weight = min(max(((y_star - mu - alpha * m_bj) ** 2 - tau2) / (alpha * alpha * v_bj), 1e-20), 1.0)
            v_bj = shrinkage_weight * v_bj
        elif prior_code == 5:
            v_bj = 1.0
            if hyperprior_mode == 1:
                shrinkage_weight = float(lambda_value)
            elif hyperprior_mode == 2:
                candidate_lambdas = np.asarray(lambda_value, dtype=float)
                m_1 = alpha * m_bj + mu
                v_1 = alpha * alpha * candidate_lambdas * v_bj + tau2
                best_index = int(np.argmax(norm.pdf(y_star, loc=m_1, scale=np.sqrt(v_1))))
                shrinkage_weight = float(candidate_lambdas[best_index])
            elif hyperprior_mode == 3:
                shrinkage_weight = (0.001 + (((y_star - alpha * m_bj - mu) ** 2 - tau2) / (2.0 * alpha * alpha * v_bj))) / 0.5
                shrinkage_weight = min(max(shrinkage_weight, 1e-20), 0.01)
            v_bj = shrinkage_weight * v_bj
        elif prior_code == 6:
            def objective(lam: float) -> float:
                lam = float(np.clip(lam, 1e-20, 1.0))
                val = (
                    -0.5 * np.log(tau2 + alpha * alpha * lam * v_bj)
                    - 0.5 * ((y_star - mu - alpha * m_bj) ** 2) / (tau2 + alpha * alpha * lam * v_bj)
                    + (a_prior - 1.0) * np.log(lam)
                    - b_prior * lam
                )
                return -val

            result = minimize_scalar(objective, bounds=(1e-20, 1.0), method="bounded")
            shrinkage_weight = float(result.x)
            v_bj = shrinkage_weight * v_bj

        psi_j = 1.0 / ((1.0 / v_bj) + ((alpha * alpha) / tau2))
        m_j = psi_j * (((1.0 / v_bj) * m_bj) + (alpha * (y_star - mu) / tau2))

        if prior_code in {1, 4, 5, 6}:
            beta_mean = m_j
            beta_var = psi_j
        elif prior_code == 2:
            beta_mean = shrinkage_weight * m_j
            beta_var = (shrinkage_weight**2) * psi_j
        else:
            i_x2 = 1.0 / (alpha * alpha)
            v2 = tau2 * i_x2
            b_ols = (y_star - mu) / alpha
            beta_mean = b_ols + lambda_value * (1.0 / np.sqrt(tau2)) * v2 * (2.0 * shrinkage_weight - 1.0)
            beta_var = v2

        return AnalyticalPosterior(
            mean=float(beta_mean),
            variance=float(beta_var),
            sigma2=float(sigma2),
            shrinkage_weight=float(shrinkage_weight),
        )


class ScalableRegression:
    """Coefficient-wise rotated regression engine used by SSBCVAR."""

    def __init__(self, analytical_case: AnalyticalShrinkageCase | None = None):
        self.analytical_case = analytical_case or AnalyticalShrinkageCase()

    def fit(
        self,
        y: np.ndarray,
        x: np.ndarray,
        a: float,
        b: float,
        prior_mean: np.ndarray,
        prior_variance: np.ndarray,
        prior_mean_grid: np.ndarray,
        prior_variance_grid: np.ndarray,
        lambda_value: float | None,
        prior_codes: np.ndarray,
        hyperprior_mode: int,
        a_prior: float,
        b_prior: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Estimate all coefficients in one equation using rotated updates."""

        n_obs, n_coefficients = x.shape
        beta_means = np.zeros(n_coefficients, dtype=float)
        beta_vars = np.zeros(n_coefficients, dtype=float)
        lambdas = np.zeros(n_coefficients, dtype=float)
        sigma2_means = np.zeros(n_coefficients, dtype=float)

        for coefficient_index in range(n_coefficients):
            keep_mask = np.ones(n_coefficients, dtype=bool)
            keep_mask[coefficient_index] = False
            m_bmj = prior_mean_grid[keep_mask, :]
            v_bmj_diag = prior_variance_grid[keep_mask, :]
            v_bmj = [np.diag(v_bmj_diag[:, column]) for column in range(v_bmj_diag.shape[1])]

            q1 = x[:, coefficient_index] / np.linalg.norm(x[:, coefficient_index])
            random_block = np.random.randn(n_obs, max(n_coefficients - 1, 1))
            q, _ = np.linalg.qr(np.column_stack([q1, random_block]), mode="complete")
            q2 = q[:, 1:]

            x_diff = x[:, keep_mask]
            y_tilde = q2.T @ y
            y_star = float(q1.T @ y)
            x_tilde = q2.T @ x_diff
            x_new = q1.T @ x_diff
            alpha = float(np.linalg.norm(x[:, coefficient_index]))

            posterior = self.analytical_case.solve(
                y_tilde=y_tilde,
                x_tilde=x_tilde,
                y_star=y_star,
                alpha=alpha,
                x_new=x_new,
                a=a,
                b=b,
                m_bj=float(prior_mean[coefficient_index]),
                v_bj=float(prior_variance[coefficient_index]),
                m_bmj_grid=m_bmj,
                v_bmj_grid=v_bmj,
                lambda_value=lambda_value,
                prior_code=int(prior_codes[coefficient_index]),
                hyperprior_mode=hyperprior_mode,
                a_prior=a_prior,
                b_prior=b_prior,
            )
            beta_means[coefficient_index] = posterior.mean
            beta_vars[coefficient_index] = posterior.variance
            lambdas[coefficient_index] = posterior.shrinkage_weight
            sigma2_means[coefficient_index] = posterior.sigma2

        return beta_means, beta_vars, lambdas, float(sigma2_means.mean())
