"""Base classes and shared result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

from factor_models.types import Array


@dataclass(slots=True)
class GibbsConfiguration:
    """Common Gibbs-sampler controls."""

    n_draws: int
    n_burn_in: int
    thinning: int = 1
    seed: int | None = None

    @property
    def n_saved_draws(self) -> int:
        """Number of posterior draws retained after burn-in and thinning."""

        kept = self.n_draws - self.n_burn_in
        if kept <= 0:
            raise ValueError("n_draws must be greater than n_burn_in.")
        return len(range(self.n_burn_in, self.n_draws, self.thinning))


@dataclass(slots=True)
class FactorModelResult:
    """Common posterior outputs for factor models."""

    factors_mean: Array
    loadings_mean: Array
    noise_variance_mean: Array
    factor_draws: Array
    loading_draws: Array
    noise_variance_draws: Array

    def reconstruct(self) -> Array:
        """Return the posterior-mean reconstruction of the observation matrix."""

        return self.factors_mean @ self.loadings_mean.T
