from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np

from ..estimators.base import LinearEstimator
from ..types import Array


@dataclass(slots=True)
class MonteCarloConfig:
    n_simulations: int = 10
    n_observations: int = 50
    n_predictors: int = 100
    n_relevant: int = 1
    rho: float = 0.1
    sigma2: float = 1.0
    random_state: int | None = None


@dataclass(slots=True)
class MonteCarloRegressionExperiment:
    config: MonteCarloConfig

    def run(self, estimators: dict[str, Callable[[], LinearEstimator]]) -> dict[str, dict[str, Array | float]]:
        rng = np.random.default_rng(self.config.random_state)
        coefficient_errors: dict[str, list[float]] = {name: [] for name in estimators}
        runtimes: dict[str, list[float]] = {name: [] for name in estimators}

        for _ in range(self.config.n_simulations):
            x, y, beta_true = self._simulate(rng)
            for name, factory in estimators.items():
                estimator = factory()
                start = perf_counter()
                estimator.fit(x, y)
                runtimes[name].append(perf_counter() - start)
                beta_hat = estimator.summary().coefficients
                coefficient_errors[name].append(float(np.linalg.norm(beta_hat - beta_true)))

        return {
            name: {
                "mean_l2_error": float(np.mean(errors)),
                "mean_runtime_seconds": float(np.mean(runtimes[name])),
            }
            for name, errors in coefficient_errors.items()
        }

    def _simulate(self, rng: np.random.Generator) -> tuple[Array, Array, Array]:
        p = self.config.n_predictors
        q = self.config.n_relevant
        correlation = np.fromfunction(lambda i, j: self.config.rho ** np.abs(i - j), (p, p))
        x = rng.normal(size=(self.config.n_observations, p)) @ np.linalg.cholesky(correlation)
        beta = np.concatenate([4.0 * (2.0 * rng.random(q) - 1.0), np.zeros(p - q)])
        y = x @ beta + np.sqrt(self.config.sigma2) * rng.normal(size=self.config.n_observations)
        return x, y, beta
