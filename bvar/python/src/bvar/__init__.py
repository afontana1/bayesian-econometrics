"""Reusable Bayesian VAR tooling."""

from bvar.config import (
    AdaptiveShrinkageConfig,
    ForecastExperimentConfig,
    FredMDDataConfig,
    MinnesotaPriorConfig,
)
from bvar.data import FredMDLoader, NumericTextLoader, PanelSize
from bvar.experiments import RecursiveForecastExperiment
from bvar.legacy import LegacyWorkflow, get_legacy_workflows, verify_legacy_workflows
from bvar.models.adaptive import AdaptiveForecastExperiment, build_default_adaptive_suite
from bvar.models.baselines import BayesianARModel, OLSVARModel
from bvar.models.compressed import CompressedTriangularVARModel
from bvar.models.minnesota import MinnesotaBVARModel
from bvar.models.selection import KuoMallickVARModel
from bvar.models.structural import SignRestrictedSVARModel, StructuralBVARFitResult
from bvar.models.ssbcvar import SSBCVARModel
from bvar.models.variational import VBDVSModel, VBVSModel

__all__ = [
    "AdaptiveForecastExperiment",
    "AdaptiveShrinkageConfig",
    "BayesianARModel",
    "CompressedTriangularVARModel",
    "ForecastExperimentConfig",
    "FredMDDataConfig",
    "FredMDLoader",
    "LegacyWorkflow",
    "KuoMallickVARModel",
    "MinnesotaBVARModel",
    "MinnesotaPriorConfig",
    "NumericTextLoader",
    "OLSVARModel",
    "PanelSize",
    "RecursiveForecastExperiment",
    "SignRestrictedSVARModel",
    "SSBCVARModel",
    "StructuralBVARFitResult",
    "VBDVSModel",
    "VBVSModel",
    "build_default_adaptive_suite",
    "get_legacy_workflows",
    "verify_legacy_workflows",
]
