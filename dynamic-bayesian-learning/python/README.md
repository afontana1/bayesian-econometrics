# Dynamic Bayesian Learning Python Port

This directory contains a Python port of the original MATLAB code now stored in `../matlab/`.

The goal of the port is not just syntax conversion. The code is reorganized into small modules with explicit responsibilities so it is easier to read, test, and extend.

## What This Implements

The model is a time-varying-parameter Bayesian VAR used for exchange-rate forecasting with:

- endogenous exchange-rate return series,
- asset-specific exogenous predictors such as `UIP`, `INT_DIFF`, and `STOCK_GROWTH`,
- global predictors such as `OIL`,
- a Minnesota-style prior,
- recursive Kalman filtering for time-varying coefficients,
- dynamic model selection using discounted predictive log likelihoods.

## Directory Layout

- `src/dynamic_bayesian_learning/config.py`: runtime configuration and hyperparameter grids.
- `src/dynamic_bayesian_learning/data.py`: loading `.mat` files into typed Python structures.
- `src/dynamic_bayesian_learning/design_matrices.py`: construction of lagged VAR and exogenous design matrices.
- `src/dynamic_bayesian_learning/priors.py`: Minnesota prior and discount-factor prior state setup.
- `src/dynamic_bayesian_learning/filtering.py`: recursive filtering and predictive likelihood evaluation.
- `src/dynamic_bayesian_learning/evaluation.py`: post-estimation model comparison and forecast selection.
- `src/dynamic_bayesian_learning/pipeline.py`: end-to-end orchestration.
- `src/dynamic_bayesian_learning/cli.py`: command-line entry point.

## Installation

The port expects Python 3.10+ and the following packages:

- `numpy`
- `scipy`

Install in editable mode from the repository root:

```bash
pip install -e ./python
```

## Running The Model

From the repository root:

```bash
dynamic-bayesian-learning
```

The default data location is:

```text
../matlab/bkks-files/CODE/Data_Store
```

which is resolved relative to the `python/` package.

You can override runtime options:

```bash
dynamic-bayesian-learning --data-dir ./matlab/bkks-files/CODE/Data_Store --lags 6 --burn-in 114 --state-covariance-scale 1.0
```

## Typical Workflow

1. Keep the original replication files under `matlab/`.
2. Install the Python package with `pip install -e ./python`.
3. Run the CLI once to confirm data loading and dependency setup.
4. Import `run_pipeline` from Python if you want to inspect intermediate arrays instead of only final summary output.

Example:

```python
from pathlib import Path

from dynamic_bayesian_learning.config import ModelConfig
from dynamic_bayesian_learning.pipeline import run_pipeline

config = ModelConfig()
results = run_pipeline(config, base_dir=Path.cwd())

print(results.evaluation_results.average_predictive_log_likelihood)
print(results.filter_results.y_pred.shape)
```

## Design Principles Used In The Port

- Separation of concerns: loading, matrix construction, priors, filtering, and evaluation are isolated into separate modules.
- Explicit data flow: the pipeline passes concrete arrays and typed result objects instead of relying on workspace globals.
- Reproducible configuration: model settings are grouped in `ModelConfig` and `HyperparameterGrid`.
- Safer numerics: SPD corrections and log-density evaluation are centralized in one place.
- Easier extension: new predictors or selection rules can be added without rewriting the full pipeline.

## Important Translation Notes

- The original MATLAB script references `cc` but comments out its assignment. In Python this is exposed as `state_covariance_scale` and defaults to `1.0`.
- MATLAB’s `var` uses sample variance. The Python port matches that with `ddof=1` where relevant.
- Numerical results may still differ slightly from MATLAB because `numpy` and MATLAB use different linear algebra implementations and floating-point routines.
- The current port is intentionally close to the original algorithm. It is organized better, but it is not yet optimized for speed.

## Output Objects

`run_pipeline(...)` returns a `PipelineResults` object with three parts:

- `model_index`: every hyperparameter combination evaluated.
- `filter_results`: arrays from the Kalman-filter stage such as coefficient paths, forecasts, errors, and predictive likelihoods.
- `evaluation_results`: chosen models over time, chosen discount factors, best forecasts, and summary inclusion counts.

This is useful if you want to build plots, diagnostics, or tests around the internal state of the model.

## Limitations

- The package currently assumes the same `.mat` file names and basic shapes as the original replication files.
- There is no plotting or report-generation layer yet.
- The current CLI prints only a compact summary. Use the Python API for deeper analysis.
- Full runtime validation against the original MATLAB outputs still needs to be done once the scientific Python stack is installed in the environment.

## If You Want To Extend It

- Add a new predictor:
  Update `data.py`, then extend the appropriate design-matrix builder and prior covariance construction.
- Change the hyperparameter grid:
  Edit `HyperparameterGrid` in `config.py`.
- Experiment with model-selection rules:
  Start in `evaluation.py`.
- Swap in a faster implementation:
  `filtering.py` is the main performance hotspot.
