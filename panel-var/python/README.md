# panel-var package

This directory contains the Python package for the `panel-var` refactor.

## Purpose

The package converts reusable parts of the original MATLAB research code into a
library that can be consumed by:

- analysts running experiments
- modelers extending priors or forecast logic
- developers integrating panel-VAR methods into larger pipelines

## Public API

The top-level package exports:

- `PanelVARSpec`
- `GibbsSamplingConfig`
- `ForecastConfig`
- `OLSPanelVAREstimator`
- `BFCSPriorEstimator`
- `BMSPriorEstimator`
- `CCPriorEstimator`
- `SSVSPriorEstimator`
- `SSSSPriorEstimator`
- `RecursivePanelVARForecaster`
- `MonteCarloExperiment`
- `ForecastingExperiment`

## Package areas

- `panel_var.config`
  Shared configuration objects.
- `panel_var.data`
  Dataset loaders.
- `panel_var.core`
  Core matrix-building and numerical helpers.
- `panel_var.estimators`
  OLS, prior estimators, and TVP filtering primitives.
- `panel_var.forecasting`
  Predictive simulation services.
- `panel_var.experiments`
  Reproducible experiment runners.

## Installation

From the repository root:

```bash
pip install -e ./python
```

## Running examples

After installation:

```bash
python examples/monte_carlo_prior_comparison.py
python examples/forecasting_prior_comparison.py
python examples/tvp_core_demo.py
```

Without installation, set `PYTHONPATH` to `python/src`.

## Status

The package already covers the reusable prior-comparison workflow and key TVP
support primitives. Remaining large-script MATLAB variants can be added on top
of the current interfaces.
