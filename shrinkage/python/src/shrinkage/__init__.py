"""Unified analyst-facing package for the shrinkage repository."""

from .bayes.lasso import AdaptiveTPriorRegression, BayesianLassoRegression
from .compat.matlab import MatlabScript, available_scripts
from .hdte.simulation import HDTESimulationConfig, generate_hdte_data
from .hdte.workflows import run_hdte_comparison
from .tvp.models import KR1TVPRegression, TVPLassoRegression

__all__ = [
    "AdaptiveTPriorRegression",
    "BayesianLassoRegression",
    "HDTESimulationConfig",
    "KR1TVPRegression",
    "MatlabScript",
    "TVPLassoRegression",
    "available_scripts",
    "generate_hdte_data",
    "run_hdte_comparison",
]
