from __future__ import annotations

"""High-level experiment orchestration for the prior-comparison workflows."""

from dataclasses import dataclass

import numpy as np

from ..config import ForecastConfig, GibbsSamplingConfig, PanelVARSpec
from ..core.design import lag_matrix
from ..core.linear_algebra import gaussian_kde_density, trace_ratio
from ..core.simulation import simulate_panel_var
from ..estimators.ols import OLSPanelVAREstimator
from ..forecasting.recursive import RecursivePanelVARForecaster
from ..results import MonteCarloSummary, RollingForecastSummary


@dataclass(slots=True)
class MonteCarloExperiment:
    """Reproduce the synthetic-data prior comparison from the MATLAB code.

    Each repetition simulates a panel VAR, fits each configured estimator, and
    records coefficient recovery metrics.
    """

    spec: PanelVARSpec
    sampling: GibbsSamplingConfig
    estimators: dict[str, object]
    seed: int | None = None

    def run(self, repetitions: int = 100) -> MonteCarloSummary:
        """Execute the Monte Carlo study and return aggregate accuracy metrics."""
        rng = np.random.default_rng(self.seed)
        mad = {name: [] for name in self.estimators}
        msd = {name: [] for name in self.estimators}
        trace_stats = {name: [] for name in self.estimators}

        for _ in range(repetitions):
            ng = self.spec.dimension
            phi = np.zeros((ng * self.spec.lags, ng))
            sigma = np.eye(ng)
            for i in range(ng * self.spec.lags):
                for j in range(ng * self.spec.lags):
                    phi[i, j] = 0.3 * (0.5 * rng.random() ** abs(i - j))
            sigma[np.triu_indices(ng, 1)] = 0.5
            sigma = sigma + sigma.T - np.eye(ng)
            yraw, phi = simulate_panel_var(100, ng, self.spec.lags, phi, sigma, seed=int(rng.integers(1_000_000)))
            ylag = lag_matrix(yraw, self.spec.lags)
            x = ylag[self.spec.lags :, :]

            for name, estimator in self.estimators.items():
                result = estimator.fit(yraw)
                a = result.posterior_mean.reshape(ng * self.spec.lags, ng, order="F")
                mad[name].append(float(np.mean(np.abs(x @ a - x @ phi))))
                msd[name].append(float(np.mean((x @ a - x @ phi) ** 2)))
                trace_stats[name].append(trace_ratio(phi, result.posterior_mean))

        return MonteCarloSummary(mad=mad, msd=msd, trace_ratio=trace_stats)


@dataclass(slots=True)
class ForecastingExperiment:
    """Run a rolling forecast comparison across multiple priors."""

    spec: PanelVARSpec
    sampling: GibbsSamplingConfig
    forecast: ForecastConfig
    estimators: dict[str, object]

    def run(self, yraw: np.ndarray) -> RollingForecastSummary:
        """Estimate each prior on rolling windows and evaluate predictive accuracy."""
        ylag = lag_matrix(yraw, self.spec.lags)
        xraw = ylag[self.spec.lags :, :]
        y_used = yraw[self.spec.lags :, :]
        t = y_used.shape[0]
        t0 = round(self.forecast.initial_window_fraction * t)
        h = self.forecast.horizon
        windows = t - h - t0 + 1
        msfe = {name: np.zeros((self.spec.n_cross_sections, h, windows)) for name in self.estimators}
        predictive_likelihood = {name: np.zeros((self.spec.n_cross_sections, h, windows)) for name in self.estimators}

        for idx, nmc in enumerate(range(t0, t - h + 1)):
            y = y_used[:nmc, :]
            x = xraw[:nmc, :]
            y_f = y_used[nmc : nmc + h, : self.spec.n_cross_sections]
            for name, estimator in self.estimators.items():
                estimation = estimator.fit(y)
                forecast = RecursivePanelVARForecaster(self.spec, self.forecast, seed=self.sampling.seed).forecast_from_posterior(
                    y,
                    x,
                    estimation,
                )
                msfe[name][:, :, idx] = (forecast.predictive_mean - y_f.T) ** 2
                for horizon in range(h):
                    for variable in range(self.spec.n_cross_sections):
                        predictive_likelihood[name][variable, horizon, idx] = gaussian_kde_density(
                            forecast.predictive_draws[:, variable, horizon],
                            y_f[horizon, variable],
                        )

        return RollingForecastSummary(msfe=msfe, predictive_likelihood=predictive_likelihood)


def default_prior_estimators(spec: PanelVARSpec, sampling: GibbsSamplingConfig) -> dict[str, object]:
    """Return the default prior-comparison estimator suite used by examples."""
    from ..estimators.priors import BFCSPriorEstimator, BMSPriorEstimator, CCPriorEstimator, SSSSPriorEstimator, SSVSPriorEstimator

    return {
        "BFCS": BFCSPriorEstimator(spec, sampling),
        "SSSS": SSSSPriorEstimator(spec, sampling),
        "BMS": BMSPriorEstimator(spec, sampling),
        "SSVS": SSVSPriorEstimator(spec, sampling),
        "CC": CCPriorEstimator(spec, sampling),
        "OLS": OLSPanelVAREstimator(spec),
    }
