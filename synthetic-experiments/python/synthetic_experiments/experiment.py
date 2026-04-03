from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from synthetic_experiments.config import ExperimentConfig, PriorKind
from synthetic_experiments.data_generation import generate_regression
from synthetic_experiments.metrics import SimulationMetrics, compute_metrics
from synthetic_experiments.sampler import BayesianRegressionSampler
from synthetic_experiments.selection import two_means_variable_selection


@dataclass(frozen=True)
class PriorSummary:
    prior: PriorKind
    conjugate: tuple[SimulationMetrics, ...]
    independent: tuple[SimulationMetrics, ...]


@dataclass(frozen=True)
class ExperimentSummary:
    config: ExperimentConfig
    results_by_prior: tuple[PriorSummary, ...]


def run_experiment(config: ExperimentConfig) -> ExperimentSummary:
    master_rng = np.random.default_rng(config.seed)
    sampler = BayesianRegressionSampler()
    summaries: list[PriorSummary] = []

    for prior in config.priors:
        conjugate_metrics: list[SimulationMetrics] = []
        independent_metrics: list[SimulationMetrics] = []

        for _ in range(config.nsim):
            dataset_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
            sample = generate_regression(config.n, config.p, config.data_generation, dataset_rng)

            conjugate_result = sampler.sample(
                y=sample.y,
                x=sample.x,
                nsave=config.nsave,
                nburn=config.nburn,
                prior=prior,
                conjugate=True,
                rng=np.random.default_rng(master_rng.integers(0, 2**32 - 1)),
            )
            conjugate_selected = two_means_variable_selection(conjugate_result.beta_draws.T)
            conjugate_metrics.append(
                compute_metrics(
                    x=sample.x,
                    beta_draws=conjugate_result.beta_draws,
                    sigma2_draws=conjugate_result.sigma2_draws,
                    beta_true=sample.beta_true,
                    selected_beta=conjugate_selected,
                )
            )

            independent_result = sampler.sample(
                y=sample.y,
                x=sample.x,
                nsave=config.nsave,
                nburn=config.nburn,
                prior=prior,
                conjugate=False,
                rng=np.random.default_rng(master_rng.integers(0, 2**32 - 1)),
            )
            independent_selected = two_means_variable_selection(independent_result.beta_draws.T)
            independent_metrics.append(
                compute_metrics(
                    x=sample.x,
                    beta_draws=independent_result.beta_draws,
                    sigma2_draws=independent_result.sigma2_draws,
                    beta_true=sample.beta_true,
                    selected_beta=independent_selected,
                )
            )

        summaries.append(
            PriorSummary(
                prior=prior,
                conjugate=tuple(conjugate_metrics),
                independent=tuple(independent_metrics),
            )
        )

    return ExperimentSummary(config=config, results_by_prior=tuple(summaries))


def summarize_results(summary: ExperimentSummary) -> str:
    lines = []
    for prior_summary in summary.results_by_prior:
        lines.append(f"Prior {prior_summary.prior.value} ({prior_summary.prior.name})")
        lines.append("  conjugate")
        lines.extend(_format_metrics(prior_summary.conjugate))
        lines.append("  independent")
        lines.extend(_format_metrics(prior_summary.independent))
        lines.append("")
    return "\n".join(lines).rstrip()


def _format_metrics(metrics_list: tuple[SimulationMetrics, ...]) -> list[str]:
    names = [
        "sigma2_mean",
        "bias_signal",
        "mse_signal",
        "false_negative",
        "false_positive",
        "true_positive",
        "prediction_error",
    ]

    rows = []
    for name in names:
        values = np.array([getattr(metric, name) for metric in metrics_list], dtype=float)
        rows.append(f"    {name}: {values.mean():.6f}")
    return rows
