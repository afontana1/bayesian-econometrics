"""Synthetic regression experiments translated from MATLAB."""

from synthetic_experiments.config import DataGenerationConfig, ExperimentConfig, PriorKind
from synthetic_experiments.experiment import run_experiment, summarize_results

__all__ = [
    "DataGenerationConfig",
    "ExperimentConfig",
    "PriorKind",
    "run_experiment",
    "summarize_results",
]
