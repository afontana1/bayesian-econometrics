"""Core Gibbs sampler for Bayesian linear regression.

The sampler is intentionally decoupled from prior-specific math.
`BayesianRegressionSampler` owns the iteration loop, while the selected
prior strategy owns initialization and latent-state updates.
"""

from __future__ import annotations

import numpy as np

from .models import MCMCConfig, PosteriorSamples, PriorKind
from .priors import ContinuousPriorStrategy, SpikeAndSlabPriorStrategy, StochasticSearchPriorStrategy
from .samplers import randn_gibbs


def make_prior_strategy(prior_kind: PriorKind):
    """Create the prior strategy object that matches the enum value."""
    if prior_kind in {
        PriorKind.STUDENT_T,
        PriorKind.BAYESIAN_LASSO,
        PriorKind.HORSESHOE_SLICE,
        PriorKind.HORSESHOE_MIXTURE,
    }:
        return ContinuousPriorStrategy(prior_kind)
    if prior_kind in {
        PriorKind.SSVS_NORMAL,
        PriorKind.SSVS_STUDENT,
        PriorKind.SSVS_LASSO,
        PriorKind.SNS_LASSO,
        PriorKind.SSVS_HORSESHOE,
    }:
        return SpikeAndSlabPriorStrategy(prior_kind)
    if prior_kind == PriorKind.SNS_NORMAL:
        return StochasticSearchPriorStrategy()
    raise ValueError(f"Unsupported prior kind: {prior_kind}")


class BayesianRegressionSampler:
    """Run Gibbs sampling for Bayesian linear regression under a chosen prior."""

    def __init__(
        self,
        prior_kind: PriorKind,
        config: MCMCConfig,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.prior_kind = prior_kind
        self.config = config
        self.rng = rng or np.random.default_rng()
        self.prior_strategy = make_prior_strategy(prior_kind)

    def sample(self, y: np.ndarray, x: np.ndarray) -> PosteriorSamples:
        """Sample posterior draws for coefficients and variance.

        Parameters
        ----------
        y:
            Response vector.
        x:
            Design matrix.
        """
        n, p = x.shape
        state = self.prior_strategy.initialize(p=p, n=n)
        beta = self.rng.normal(size=p)

        beta_draws = np.zeros((self.config.nsave, p))
        sigma2_draws = np.zeros(self.config.nsave)
        gamma_draws = np.zeros((self.config.nsave, p)) if self.prior_strategy.uses_model_indicators else None
        pi0_draws = np.zeros(self.config.nsave) if self.prior_strategy.uses_model_indicators else None

        c = 0.1
        d = 0.1

        print("Iteration 0000", end="", flush=True)
        for iteration in range(1, self.config.total_draws + 1):
            if iteration % self.config.progress_every == 0:
                print(f"\rIteration {iteration:04d}", end="", flush=True)

            qinv = np.diag(1.0 / state.q)
            sse = np.sum((y - x @ beta) ** 2)
            shape = c + 0.5 * n + 0.5 * p
            scale = d + 0.5 * sse + 0.5 * beta.T @ qinv @ beta
            sigma2 = 1.0 / self.rng.gamma(shape=shape, scale=1.0 / scale)

            beta = randn_gibbs(y=y, x=x, lambda_diag=state.q, sigma2=sigma2, rng=self.rng)
            state = self.prior_strategy.update(y=y, x=x, beta=beta, sigma2=sigma2, state=state, rng=self.rng)

            if iteration > self.config.nburn:
                idx = iteration - self.config.nburn - 1
                beta_draws[idx, :] = self.prior_strategy.store_beta(beta, state)
                sigma2_draws[idx] = sigma2
                if gamma_draws is not None and state.gamma is not None:
                    gamma_draws[idx, :] = state.gamma
                if pi0_draws is not None and state.pi0 is not None:
                    pi0_draws[idx] = state.pi0

        print("\r", end="")
        return PosteriorSamples(
            beta_draws=beta_draws,
            sigma2_draws=sigma2_draws,
            gamma_draws=gamma_draws,
            pi0_draws=pi0_draws,
        )
