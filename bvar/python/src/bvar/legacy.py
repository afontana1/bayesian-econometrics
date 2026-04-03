"""Registry of preserved legacy MATLAB workflows and their Python coverage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LegacyWorkflow:
    """Describes one original repository workflow and how it is preserved."""

    family: str
    name: str
    matlab_entry: str
    purpose: str
    python_status: str
    python_interface: str | None = None


LEGACY_WORKFLOWS: tuple[LegacyWorkflow, ...] = (
    LegacyWorkflow(
        family="Adaptive_BVAR",
        name="Adaptive Forecasting",
        matlab_entry="matlab/Adaptive_BVAR/FORECASTING.m",
        purpose="Recursive adaptive SSBCVAR forecasting with posterior summaries.",
        python_status="ported",
        python_interface="bvar.models.adaptive.AdaptiveForecastExperiment",
    ),
    LegacyWorkflow(
        family="BCVAR",
        name="Compressed VAR Forecasting",
        matlab_entry="matlab/BCVAR/FORECASTING.m",
        purpose="Recursive forecasting across compressed VAR and benchmark families.",
        python_status="ported",
        python_interface="bvar.experiments.RecursiveForecastExperiment",
    ),
    LegacyWorkflow(
        family="VBDVS_CODE_v2",
        name="Empirical Forecasting",
        matlab_entry="matlab/VBDVS_CODE_v2/EMPIRICAL_EXERCISE/FORECASTING.m",
        purpose="High-dimensional forecasting with variational and benchmark models.",
        python_status="partial",
        python_interface="bvar.models.variational.VBDVSModel",
    ),
    LegacyWorkflow(
        family="VBDVS_CODE_v2",
        name="Full Sample Analysis",
        matlab_entry="matlab/VBDVS_CODE_v2/EMPIRICAL_EXERCISE/FULL_SAMPLE.m",
        purpose="Full-sample variational analysis and figure generation.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="VBDVS_CODE_v2",
        name="Monte Carlo",
        matlab_entry="matlab/VBDVS_CODE_v2/MONTE_CARLO/MONTE_CARLO.m",
        purpose="Monte Carlo benchmarking for dynamic variable selection algorithms.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="BVAR_Structural_Restrictions",
        name="Empirical Part A",
        matlab_entry="matlab/BVAR_Structural_Restrictions/EMPIRICAL_PART_A/BVAR_FSR.m",
        purpose="Sign-restricted structural BVAR estimation and impulse responses.",
        python_status="ported",
        python_interface="bvar.models.structural.SignRestrictedSVARModel",
    ),
    LegacyWorkflow(
        family="BVAR_Structural_Restrictions",
        name="Empirical Part B",
        matlab_entry="matlab/BVAR_Structural_Restrictions/EMPIRICAL_PART_B/BVAR_FSR.m",
        purpose="Extended sign-restricted structural BVAR exercise.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="BVAR_Structural_Restrictions",
        name="Monte Carlo",
        matlab_entry="matlab/BVAR_Structural_Restrictions/MONTE_CARLO/MONTE_CARLO.m",
        purpose="Monte Carlo study for fast structural restriction algorithms.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="VAR_Selection",
        name="Variable Selection Demo",
        matlab_entry="matlab/VAR_Selection/VAR_SELECTION.m",
        purpose="Gibbs variable selection in a toy VAR setting.",
        python_status="ported",
        python_interface="bvar.models.selection.KuoMallickVARModel",
    ),
    LegacyWorkflow(
        family="VAR_Selection",
        name="TVP Variable Selection Demo",
        matlab_entry="matlab/VAR_Selection/TVP_VAR_SELECTION.m",
        purpose="Time-varying parameter variable selection in a toy VAR setting.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="VAR_VARIABLE_SELECTION",
        name="Forecasting Workflows",
        matlab_entry="matlab/VAR_VARIABLE_SELECTION/FORE_KM_VAR.m",
        purpose="Recursive forecasting with variable-selection VAR families.",
        python_status="ported",
        python_interface="bvar.models.selection.KuoMallickVARModel",
    ),
    LegacyWorkflow(
        family="BVAR_Analytical",
        name="Analytical BVAR Demo",
        matlab_entry="matlab/BVAR_Analytical/BVAR_ANALYT.m",
        purpose="Analytical BVAR estimation and forecasting demo.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="BVAR_FULL",
        name="Full BVAR Demo",
        matlab_entry="matlab/BVAR_FULL/BVAR_FULL.m",
        purpose="Full BVAR estimation and forecasting demo.",
        python_status="preserved_in_matlab",
    ),
    LegacyWorkflow(
        family="BVAR_Gibbs",
        name="Gibbs BVAR Demo",
        matlab_entry="matlab/BVAR_Gibbs/BVAR_GIBBS.m",
        purpose="MCMC BVAR estimation and forecasting demo.",
        python_status="preserved_in_matlab",
    ),
)


def get_legacy_workflows() -> tuple[LegacyWorkflow, ...]:
    """Return the catalog of preserved original workflows."""

    return LEGACY_WORKFLOWS


def verify_legacy_workflows(repo_root: Path) -> list[str]:
    """Return a list of registry entries whose MATLAB files are missing."""

    missing: list[str] = []
    for workflow in LEGACY_WORKFLOWS:
        if not (repo_root / workflow.matlab_entry).exists():
            missing.append(workflow.matlab_entry)
    return missing
