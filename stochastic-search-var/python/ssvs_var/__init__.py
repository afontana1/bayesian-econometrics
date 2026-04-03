"""Reusable Bayesian SSVS VAR library.

The package exposes a high-level sampler API for analysts as well as
lower-level building blocks for modelers who want to customize priors,
design matrices, and simulation workflows.
"""

from .config import RegressionPriorConfig, SamplerConfig, SSVSPriorConfig
from .results import SSVSResult
from .sampler import BayesianSSVSVAR
from .simulation import VARSimulationSpec, simulate_var

__all__ = [
    "BayesianSSVSVAR",
    "RegressionPriorConfig",
    "SamplerConfig",
    "SSVSPriorConfig",
    "SSVSResult",
    "VARSimulationSpec",
    "simulate_var",
]
