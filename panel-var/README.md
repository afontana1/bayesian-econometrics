# panel-var

`panel-var` is a refactor of the original MATLAB research code into a reusable
Python library for panel VAR and time-varying panel VAR workflows.

The repository preserves the original research scripts and data while exposing
the reusable pieces as a package with explicit interfaces for:

- model specification
- data loading
- estimation
- forecasting
- experiment orchestration

## Repository layout

```text
matlab/
  LARGE_PVAR/      # preserved original MATLAB large-model scripts
  PVAR_PRIOR/      # preserved original MATLAB prior-comparison scripts
python/
  src/panel_var/   # Python package
examples/          # runnable scripts using the Python library
```

## What is implemented

The Python package currently includes:

- panel-VAR design-matrix builders
- simulation utilities for panel VAR and simple TVP panel VAR processes
- an OLS benchmark estimator
- Bayesian prior estimators:
  - `BFCS`
  - `BMS`
  - `CC`
  - `SSVS`
  - `SSSS`
- recursive multi-step predictive simulation
- rolling forecast and Monte Carlo experiment runners
- reusable TVP filtering primitives for the large-model code path

The original MATLAB code is preserved intact under `matlab/`. Some large-scale
MATLAB experiment scripts, especially the full DPS/DMA workflow and `GLP`, are
not yet ported one-for-one into Python, but the Python architecture has clear
extension points for them.

## Design principles

The refactor is organized around `SOLID` and `GRASP` principles:

- `Single Responsibility`: loaders load data, estimators fit models, forecasters
  simulate predictions, and experiments coordinate runs.
- `Open/Closed`: new priors or forecasting strategies can be added without
  rewriting the existing experiment layer.
- `Liskov / Interface Segregation`: estimators expose the same `fit(y)` style
  interface and return the same result type.
- `Dependency Inversion`: high-level experiments depend on result objects and
  estimator interfaces, not on script-specific globals.
- `GRASP Controller`: experiment classes orchestrate workflows.
- `GRASP Information Expert`: estimators own inference logic, loaders own file
  access, and forecasting classes own predictive simulation.

## Algorithm overview

### 1. Prior-comparison panel VAR workflow

This reproduces the structure of the original `PVAR_PRIOR` MATLAB code.

The workflow is:

1. define a panel VAR specification with `N` cross-sections, `G` variables per
   cross-section, and `p` lags
2. transform raw observations into lagged stacked regression matrices
3. fit one or more estimators
4. draw or summarize posterior coefficients
5. simulate recursive forecasts
6. score accuracy with metrics such as `MSFE`, predictive density values, `MAD`,
   `MSD`, and trace-style coefficient recovery measures

Implemented estimators:

- `OLS`: baseline stacked panel VAR estimated by ordinary least squares
- `BFCS`: factor/clustering/selection prior with latent coefficient states
- `BMS`: mixture shrinkage prior with clustered coefficient behavior
- `CC`: Canova-Ciccarelli style structured low-dimensional coefficient prior
- `SSVS`: stochastic search variable selection over coefficients
- `SSSS`: structured stochastic search over dynamic interdependence and
  cross-sectional homogeneity restrictions

### 2. Time-varying parameter support

The package also includes reusable primitives from the `LARGE_PVAR` MATLAB code:

- loading-matrix construction for structured latent states
- state-space regression matrix construction
- a Kalman filter / smoother for TVP panel VARs

This is the reusable core needed to build the larger DPS/DMA workflows in Python.

## Installation

Use a Python environment with at least Python `3.11`.

Install the package in editable mode from the repository root:

```bash
pip install -e ./python
```

Main dependencies declared by the package:

- `numpy`
- `scipy`
- `pandas`

## How to run the code

### Run an example script

From the repository root:

```bash
$env:PYTHONPATH="python/src"
python examples/monte_carlo_prior_comparison.py
```

```bash
$env:PYTHONPATH="python/src"
python examples/forecasting_prior_comparison.py
```

```bash
$env:PYTHONPATH="python/src"
python examples/tvp_core_demo.py
```

If you install the package with `pip install -e ./python`, you do not need to
set `PYTHONPATH`.

### Run a custom experiment

Minimal prior-comparison setup:

```python
from panel_var.config import ForecastConfig, GibbsSamplingConfig, PanelVARSpec
from panel_var.data.loaders import load_prior_forecasting_panel
from panel_var.experiments.pvar_prior import ForecastingExperiment, default_prior_estimators

spec = PanelVARSpec(n_cross_sections=10, n_variables_per_section=3, lags=1)
sampling = GibbsSamplingConfig(saved_draws=200, burn_in=100, seed=42)
forecast = ForecastConfig(horizon=12, initial_window_fraction=0.6)

y = load_prior_forecasting_panel(n_cross_sections=spec.n_cross_sections)
estimators = default_prior_estimators(spec, sampling)

summary = ForecastingExperiment(
    spec=spec,
    sampling=sampling,
    forecast=forecast,
    estimators=estimators,
).run(y)
```

Minimal direct estimator usage:

```python
from panel_var.config import GibbsSamplingConfig, PanelVARSpec
from panel_var.data.loaders import load_prior_forecasting_panel
from panel_var.estimators.priors import BFCSPriorEstimator

spec = PanelVARSpec(n_cross_sections=10, n_variables_per_section=3, lags=1)
sampling = GibbsSamplingConfig(saved_draws=200, burn_in=100, seed=42)
y = load_prior_forecasting_panel(n_cross_sections=spec.n_cross_sections)

estimator = BFCSPriorEstimator(spec, sampling)
result = estimator.fit(y)
print(result.posterior_mean.shape)
```

## Package structure

Key modules:

- `python/src/panel_var/config.py`
  Configuration dataclasses for model structure, Gibbs sampling, and forecasting.
- `python/src/panel_var/data/loaders.py`
  Data access helpers for preserved MATLAB datasets.
- `python/src/panel_var/core/design.py`
  Lag-matrix and state-space design matrix constructors.
- `python/src/panel_var/core/linear_algebra.py`
  Stable matrix operations, Gaussian density helpers, KDE, Wishart draws.
- `python/src/panel_var/estimators/ols.py`
  OLS benchmark estimator.
- `python/src/panel_var/estimators/priors.py`
  Bayesian prior estimators.
- `python/src/panel_var/forecasting/recursive.py`
  Recursive predictive simulation.
- `python/src/panel_var/estimators/tvp.py`
  TVP Kalman filter / smoother primitives.
- `python/src/panel_var/experiments/pvar_prior.py`
  High-level Monte Carlo and rolling forecast orchestration.

## Examples

The `examples/` folder contains:

- `monte_carlo_prior_comparison.py`
  Small Monte Carlo run comparing prior estimators on simulated data.
- `forecasting_prior_comparison.py`
  Rolling forecast comparison on the preserved panel dataset.
- `tvp_core_demo.py`
  Demonstration of the reusable TVP filtering components.

## Documentation in code

Public Python modules, classes, and the main workflow methods now include
descriptive docstrings. The intent is that analysts and modelers can inspect the
package from an IDE and understand:

- what object to instantiate
- what data shape is expected
- what the algorithm is doing at a high level
- what output object is returned

## Validation

The package was syntax-checked with:

```bash
python -m compileall python/src examples
```

Full runtime validation still depends on installing the declared Python
dependencies locally.
