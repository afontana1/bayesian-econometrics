from __future__ import annotations

"""Configuration objects for reusable panel-VAR workflows."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PanelVARSpec:
    """Structural definition of a panel VAR.

    Attributes:
        n_cross_sections: Number of entities in the panel, such as countries.
        n_variables_per_section: Number of variables observed for each entity.
        lags: Number of autoregressive lags in the VAR.
    """

    n_cross_sections: int
    n_variables_per_section: int
    lags: int

    @property
    def dimension(self) -> int:
        """Return the total number of observed variables in each time slice."""
        return self.n_cross_sections * self.n_variables_per_section


@dataclass(frozen=True, slots=True)
class GibbsSamplingConfig:
    """Sampling controls for MCMC-based estimators.

    Attributes:
        saved_draws: Number of posterior draws retained after burn-in.
        burn_in: Number of initial draws discarded.
        print_every: Intended logging frequency for long samplers.
        seed: Optional random seed for reproducible runs.
    """

    saved_draws: int
    burn_in: int
    print_every: int = 100
    seed: int | None = None

    @property
    def total_draws(self) -> int:
        """Return the total number of Gibbs iterations."""
        return self.saved_draws + self.burn_in


@dataclass(frozen=True, slots=True)
class ForecastConfig:
    """Configuration for recursive forecasting experiments.

    Attributes:
        horizon: Number of periods to forecast ahead.
        initial_window_fraction: Fraction of the sample used for the first
            estimation window in a rolling forecast exercise.
    """

    horizon: int
    initial_window_fraction: float = 0.6
