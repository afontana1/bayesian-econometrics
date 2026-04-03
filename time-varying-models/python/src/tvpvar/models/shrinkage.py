"""High-level shrinkage TVP-VAR estimator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import SamplerConfig, ShrinkagePriorConfig, TvpVarConfig, VPriorChoice
from ..interfaces import BayesianTimeVaryingModel
from ..results import PosteriorSummary, TvpVarPosteriorDraws, TvpVarResult
from ..samplers.coefficients import CoefficientSampler
from ..samplers.covariance import CovarianceSampler, SigmaPrior, StructuralPrior
from .base import prepare_tvp_var_data


@dataclass
class ShrinkageTvpVarModel(BayesianTimeVaryingModel):
    """Reusable estimator for the Korobilis shrinkage TVP-VAR."""

    model_config: TvpVarConfig = TvpVarConfig()
    sampler_config: SamplerConfig = SamplerConfig()
    prior_config: ShrinkagePriorConfig = ShrinkagePriorConfig()

    def fit(self, y: np.ndarray, labels: np.ndarray | None = None) -> TvpVarResult:
        """Estimate the TVP-VAR on a `T x p` matrix of observations."""

        prepared = prepare_tvp_var_data(y, self.model_config.lags)
        rng = np.random.default_rng(self.sampler_config.seed)
        coefficient_sampler = CoefficientSampler(rng)
        covariance_sampler = CovarianceSampler(rng)

        t = prepared.t
        p = prepared.p
        m = prepared.m
        lags = self.model_config.lags
        z_blocks = prepared.z_blocks
        y_values = prepared.y

        alpha_prior_mean = self._build_alpha_prior_mean(p, lags)
        alpha_prior_precision = np.eye(m, dtype=float)
        a0 = StructuralPrior(
            mean=np.zeros(p * (p - 1) // 2, dtype=float),
            covariance=self.prior_config.a0_variance_scale * np.eye(p * (p - 1) // 2, dtype=float),
        )
        sigma0 = SigmaPrior(
            mean=self.prior_config.sigma0_mean * np.ones(p, dtype=float),
            covariance=self.prior_config.sigma0_variance_scale * np.eye(p, dtype=float),
        )
        s_prmean, s_prvar = self._build_structural_priors(p)
        rho2 = self.prior_config.rho2_scale * np.ones(p, dtype=float)

        alpha_t_draw = np.zeros((m, t), dtype=float)
        q_draw = 1e-4 * np.eye(m, dtype=float)
        h_t = np.repeat(np.eye(p)[None, :, :], t, axis=0)
        sblock_draw = self._initial_s_blocks(p)
        a_t_draw = np.zeros((p * (p - 1) // 2, t), dtype=float)
        log_volatility = np.log(rng.random((t, p)) + 1e-3)
        sigma_state_var = 0.01 * np.ones(p, dtype=float)

        n_saved = self.sampler_config.n_saved_draws
        beta_draws = np.zeros((m, t, n_saved), dtype=float)
        beta0_draws = np.zeros((m, n_saved), dtype=float)
        tau2_draws = np.zeros((m, n_saved), dtype=float)
        covariance_draws = np.zeros((p, p, t, n_saved), dtype=float)
        structural_impact_draws = np.zeros((p, p, t, n_saved), dtype=float)

        saved_index = 0
        total_iterations = self.sampler_config.n_draws + self.sampler_config.burn_in
        for iteration in range(1, total_iterations + 1):
            static_posterior = coefficient_sampler.draw_initial_condition(
                y=y_values,
                z_blocks=z_blocks,
                alpha_paths=alpha_t_draw,
                covariance_paths=h_t,
                alpha_prior_mean=alpha_prior_mean,
                alpha_prior_precision=alpha_prior_precision,
            )
            alpha_draw = static_posterior.draw

            if self.prior_config.vprior is VPriorChoice.JEFFREYS:
                tau2, alpha_prior_precision = coefficient_sampler.draw_tau2_jeffreys(
                    alpha_draw=alpha_draw,
                    n_series=p,
                    intercept_variance=self.prior_config.intercept_variance,
                )
            else:
                tau2, alpha_prior_precision = coefficient_sampler.draw_tau2_inverse_gamma(
                    alpha_draw=alpha_draw,
                    n_series=p,
                    lags=lags,
                    phi1=self.prior_config.phi1,
                    phi2=self.prior_config.phi2,
                    intercept_variance=self.prior_config.intercept_variance,
                )

            alpha_t_draw = coefficient_sampler.draw_time_varying_coefficients(
                y=y_values,
                z_blocks=z_blocks,
                covariance_paths=h_t,
                alpha_draw=alpha_draw,
                q_draw=q_draw,
            )
            q_draw = coefficient_sampler.draw_q(
                alpha_paths=alpha_t_draw,
                tau2=tau2,
                n_series=p,
                lags=lags,
                kappa1=self.prior_config.kappa1,
                kappa2=self.prior_config.kappa2,
                qprior=self.prior_config.qprior,
                max_diagonal_q=self.prior_config.max_diagonal_q,
            )

            beta_t_draw = alpha_t_draw + alpha_draw[:, None]
            residuals = np.stack([y_values[time] - z_blocks[time] @ beta_t_draw[:, time] for time in range(t)], axis=0)

            a_t_draw, sblock_draw = covariance_sampler.draw_a_states(
                yhat=residuals,
                h2=log_volatility,
                a0=a0,
                sblockdraw=sblock_draw,
                s_prmean=s_prmean,
                s_prvar=s_prvar,
            )

            cap_a_t = self._build_a_matrices(a_t_draw, p, t)
            log_volatility, sigma_state_var = covariance_sampler.draw_sigma_states(
                yhat=residuals,
                cap_a_t=cap_a_t,
                h2=log_volatility,
                sig2=sigma_state_var,
                sigma_prior=sigma0,
                rho1=self.prior_config.rho1,
                rho2=rho2,
            )
            h_t = self._build_covariance_paths(cap_a_t, log_volatility)
            structural_impact = self._build_structural_impact_paths(cap_a_t, log_volatility)

            if iteration > self.sampler_config.burn_in and iteration % self.sampler_config.thin == 0:
                beta_draws[:, :, saved_index] = beta_t_draw
                beta0_draws[:, saved_index] = alpha_draw
                tau2_draws[:, saved_index] = tau2
                covariance_draws[:, :, :, saved_index] = np.transpose(h_t, (1, 2, 0))
                structural_impact_draws[:, :, :, saved_index] = np.transpose(structural_impact, (1, 2, 0))
                saved_index += 1

        draws = TvpVarPosteriorDraws(
            beta=beta_draws,
            beta0=beta0_draws,
            tau2=tau2_draws,
            covariance=covariance_draws,
            structural_impact=structural_impact_draws,
        )
        summary = PosteriorSummary(
            beta_mean=np.mean(beta_draws, axis=2),
            covariance_mean=np.mean(covariance_draws, axis=3),
            structural_impact_mean=np.mean(structural_impact_draws, axis=3),
        )
        return TvpVarResult(draws=draws, summary=summary, labels=labels)

    def _build_alpha_prior_mean(self, p: int, lags: int) -> np.ndarray:
        """Build the Minnesota-style prior mean used by the MATLAB implementation."""

        aa = np.hstack((np.zeros((p, 1)), np.zeros((p, p)), np.zeros((p, p * (lags - 1)))))
        return aa.reshape(-1, order="F")

    def _build_structural_priors(self, p: int) -> tuple[list[np.ndarray], np.ndarray]:
        """Create block priors for the lower-triangular structural covariance states."""

        size_s = np.arange(1, p + 1)
        total_dim = p * (p - 1) // 2
        va = np.eye(total_dim, dtype=float)
        s_prmean: list[np.ndarray] = []
        s_prvar = np.zeros(p - 1, dtype=float)
        start = 0
        for equation in range(1, p):
            stop = start + equation
            block = (self.prior_config.structural_scale**2) * (1.0 + size_s[equation - 1]) * va[start:stop, start:stop]
            s_prmean.append(block)
            s_prvar[equation - 1] = 1.0 + size_s[equation - 1]
            start = stop
        return s_prmean, s_prvar

    def _initial_s_blocks(self, p: int) -> list[np.ndarray]:
        """Initialize the block-diagonal covariance matrices for `A_t`."""

        return [0.1 * np.eye(equation, dtype=float) for equation in range(1, p)]

    def _build_a_matrices(self, a_t_draw: np.ndarray, p: int, t: int) -> np.ndarray:
        """Convert stacked lower-triangular state vectors into `A_t` matrices."""

        matrices = np.repeat(np.eye(p)[None, :, :], t, axis=0)
        for time in range(t):
            index = 0
            for row in range(1, p):
                matrices[time, row, :row] = a_t_draw[index : index + row, time]
                index += row
        return matrices

    def _build_covariance_paths(self, cap_a_t: np.ndarray, log_volatility: np.ndarray) -> np.ndarray:
        """Reconstruct reduced-form covariance matrices from `A_t` and log-volatility paths."""

        t, p, _ = cap_a_t.shape
        covariance_paths = np.zeros((t, p, p), dtype=float)
        structural_impact = self._build_structural_impact_paths(cap_a_t, log_volatility)
        for time in range(t):
            covariance_paths[time] = structural_impact[time] @ structural_impact[time].T
        return covariance_paths

    def _build_structural_impact_paths(self, cap_a_t: np.ndarray, log_volatility: np.ndarray) -> np.ndarray:
        """Construct the structural impact matrices implied by `A_t` and log volatility."""

        t, p, _ = cap_a_t.shape
        impact_paths = np.zeros((t, p, p), dtype=float)
        sigma_t = np.exp(0.5 * log_volatility)
        for time in range(t):
            impact_paths[time] = np.linalg.inv(cap_a_t[time]) @ np.diag(sigma_t[time])
        return impact_paths
