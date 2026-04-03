# BVAR Library

This repository now separates the original MATLAB replication code from a reusable Python library:

- `matlab/`: preserved source material from the original replication packages.
- `python/`: the new Python package source under `python/src/bvar`.
- `examples/`: runnable scripts that show how an analyst or modeler would use the Python library.
- top-level `.pdf` files: kept at the repository root as requested.

The Python port now covers the main reusable model families from the original MATLAB repository:

- adaptive SSBCVAR models from `Adaptive_BVAR`,
- baseline OLS VAR and Bayesian AR models used in `BCVAR`,
- Minnesota-prior BVAR models,
- compressed triangular VAR models,
- Gibbs variable-selection VAR models inspired by `VAR_SELECTION` and `VAR_VARIABLE_SELECTION`.
- variational dynamic variable-selection models inspired by `VBDVS_CODE_v2`,
- structural Bayesian VARs with sign restrictions inspired by `BVAR_Structural_Restrictions`.

The remaining MATLAB material is preserved under `matlab/` so more paper-specific algorithms can continue to be ported behind the same interfaces.

## What The Python Code Does

The Python library converts the script-oriented MATLAB adaptive BVAR workflow into reusable components:

- `FredMDLoader` loads the original FRED-MD workbook, applies the published transformation codes, and returns a panel ready for modeling.
- `SSBCVARModel` implements the adaptive spike-and-slab Bayesian compressed VAR logic as a reusable model object with `fit(...)` and `forecast(...)`.
- `OLSVARModel`, `BayesianARModel`, `MinnesotaBVARModel`, and `CompressedTriangularVARModel` cover the baseline and compressed forecasting families from `BCVAR`.
- `KuoMallickVARModel` ports the Gibbs variable-selection workflow into a reusable model class.
- `VBDVSModel` and `VBVSModel` port the variational variable-selection regressions used in the high-dimensional forecasting code.
- `SignRestrictedSVARModel` ports the structural sign-restriction BVAR workflow and exposes impulse responses plus DIC-style diagnostics.
- `RecursiveForecastExperiment` provides a generic recursive backtest API for any model that follows the forecasting interface.
- `AdaptiveForecastExperiment` remains as a specialized experiment runner that preserves adaptive-model outputs such as inclusion probabilities.
- `build_default_adaptive_suite(...)` builds the three adaptive model variants mirrored from the MATLAB driver.

The design aims to be usable from two perspectives:

- Analyst perspective: load a dataset, select a standard model suite, run a forecasting experiment, inspect metrics.
- Modeler perspective: instantiate models directly, tune prior objects, swap implementations, or add new model classes without rewriting experiment code.

## Design Principles

The Python refactor is structured around reusable interfaces and separation of concerns:

- SOLID:
  - single-purpose modules for data loading, priors, inference, metrics, and orchestration,
  - model interfaces separated from experiment runners,
  - configuration carried by dataclasses instead of hard-coded script globals.
- GRASP:
  - information expert: data loaders own data parsing, models own estimation, experiment classes own recursive evaluation,
  - low coupling: the experiment depends on the forecasting interface, not on a specific model implementation,
  - high cohesion: each module has one modeling responsibility.

## Repository Layout

```text
.
|-- KoKo_Manual.pdf
|-- koop_korobilis_Foundations_and_Trends_2010.pdf
|-- matlab/
|   |-- Adaptive_BVAR/
|   |-- BCVAR/
|   |-- ...
|-- python/
|   |-- src/
|   |   |-- bvar/
|-- examples/
|   |-- adaptive_forecasting.py
|-- pyproject.toml
|-- README.md
```

## Installation

Create an environment and install the package in editable mode from the repository root:

```bash
pip install -e .
```

The package depends on:

- `numpy`
- `pandas`
- `scipy`
- `openpyxl`

## Running The Example

From the repository root:

```bash
python examples/adaptive_forecasting.py
```

That example:

1. loads `matlab/Adaptive_BVAR/data/FREDMD.xlsx`,
2. transforms the data into the selected panel,
3. builds the default adaptive SSBCVAR model suite,
4. runs recursive forecasting,
5. prints average MSFE summaries.

## Main Python Modules

- `python/src/bvar/config.py`
  - dataclass-based configuration for data, priors, shrinkage, and experiments.
- `python/src/bvar/data.py`
  - FRED-MD loading, plain numeric text loading, and panel selection logic.
- `python/src/bvar/transforms.py`
  - FRED-MD transformation codes.
- `python/src/bvar/experiments.py`
  - generic recursive forecasting runner.
- `python/src/bvar/priors.py`
  - Minnesota-moment prior construction.
- `python/src/bvar/inference.py`
  - rotated regression updates and adaptive shrinkage logic.
- `python/src/bvar/models/baselines.py`
  - OLS VAR and Bayesian AR benchmark models.
- `python/src/bvar/models/minnesota.py`
  - Minnesota-prior BVAR.
- `python/src/bvar/models/compressed.py`
  - compressed triangular VAR with random projections.
- `python/src/bvar/models/selection.py`
  - Gibbs variable-selection VAR.
- `python/src/bvar/models/variational.py`
  - variational dynamic and static variable-selection regression models.
- `python/src/bvar/models/structural.py`
  - sign-restricted structural BVAR estimation and impulse responses.
- `python/src/bvar/models/ssbcvar.py`
  - reusable SSBCVAR model implementation.
- `python/src/bvar/models/adaptive.py`
  - recursive experiment orchestration and default model suite factory.
- `python/src/bvar/metrics.py`
  - forecast evaluation metrics.

## Algorithm Summary

The adaptive BVAR pipeline follows the original MATLAB workflow:

1. Transform macroeconomic series using the FRED-MD transformation codes.
2. Build a lagged VAR design matrix.
3. For each equation, construct Minnesota-style prior moments.
4. Apply the scalable rotated-regression update to estimate coefficients under adaptive shrinkage.
5. Recover the covariance structure equation-by-equation.
6. Convert the VAR to companion form.
7. Produce multi-step forecasts recursively over an expanding estimation window.
8. Evaluate mean squared forecast errors and predictive likelihoods.

## Examples

- `examples/adaptive_forecasting.py`
  - runs the adaptive SSBCVAR model suite on the FRED-MD workbook.
- `examples/bcvar_family_forecasting.py`
  - compares OLS VAR, Bayesian AR, Minnesota BVAR, and compressed VAR models on the same panel.
- `examples/variable_selection.py`
  - runs the Kuo-Mallick variable-selection VAR on the original text dataset.
- `examples/variational_selection.py`
  - demonstrates the variational VBDVS and VBVS regressions.
- `examples/structural_restrictions.py`
  - runs a reduced Gibbs configuration of the sign-restricted structural BVAR and prints IRF diagnostics.

## Extending The Library

To add another Bayesian VAR family:

1. create a new model class that follows the `BayesianForecaster` interface,
2. keep model-specific priors and inference in separate modules,
3. reuse `AdaptiveForecastExperiment` or add another experiment runner if the evaluation protocol differs.

## Notes

- The MATLAB source is preserved intact under `matlab/`.
- The current Python library covers the main reusable model families, but not every paper-specific utility, plotting script, or Monte Carlo replication harness has been ported yet.
- The top-level PDFs were intentionally left at the repository root.

## No Functional Loss

The repository is structured so there is no functional loss during the migration:

- all original MATLAB workflows remain under `matlab/`,
- the Python library exposes the reusable algorithm families,
- workflows not yet generalized in Python are explicitly preserved instead of removed.

The workflow registry and compatibility verification live in:

- `COMPATIBILITY.md`
- `python/src/bvar/legacy.py`
- `examples/list_workflows.py`
