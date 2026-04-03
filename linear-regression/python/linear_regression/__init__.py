"""Bayesian linear regression demos rewritten from MATLAB."""

from .bayes_regression import BayesianRegressionSampler, make_prior_strategy
from .data_generation import generate_regression_data
from .models import MCMCConfig, PosteriorSamples, PriorKind, RegressionData, RegressionGeneratorOptions

__all__ = [
    "BayesianRegressionSampler",
    "MCMCConfig",
    "PosteriorSamples",
    "PriorKind",
    "RegressionData",
    "RegressionGeneratorOptions",
    "generate_regression_data",
    "make_prior_strategy",
]
