# FACTOR_DMA

This repository contains a refactor of an older MATLAB forecasting project based on dynamic model averaging and related benchmark models for UK macroeconomic forecasting.

The original code replicated the forecasting exercises from:

Koop and Korobilis (2011), "UK Macroeconomic Forecasting with Many Predictors: Which Models Forecast Best and When do they do So?", *Economic Modelling*, 28, 2307-2318.

## Repository Layout

- `matlab/`
  The original MATLAB code and source data files, preserved for archival and reference.
- `python/`
  The Python port and refactor. This is the main implementation going forward.
- `python/data/`
  CSV exports used by the Python runtime.

## What The Code Does

The project studies forecasting with many predictors by compressing groups of macroeconomic variables into latent factors and then combining many candidate models over time.

At a high level, the workflow is:

1. Load UK macroeconomic data from CSV files.
2. Choose a target series such as industrial output or CPI inflation.
3. Transform the target into a direct multi-step forecasting target.
4. Group predictors into economically meaningful blocks such as international, output, prices, demand, finance, money, housing, and labour.
5. Extract one principal-component factor from each block.
6. Build many candidate forecasting models from different combinations of factor blocks and their lags.
7. Estimate each candidate model recursively with time-varying coefficients.
8. Update the probability of each model over time using predictive performance.
9. Combine the model forecasts using those probabilities.
10. Compare DMA against benchmark models including recursive OLS, TVP-AR, UC-SV, and structural-break models.

## MATLAB vs Python

The MATLAB tree is retained for reference and replication only.

The Python tree restructures the code into reusable modules:

- shared data loading
- shared lag and transformation utilities
- shared Bayesian/state-space helpers
- a dedicated DMA engine
- benchmark model runners
- a command-line interface

## Python Package Structure

Main Python modules:

- `factor_dma.data`
  Loads the converted CSV data files.
- `factor_dma.transforms`
  Implements factor extraction, lag creation, and target transformations.
- `factor_dma.stats`
  Small helper routines such as predictive likelihood and combination generation.
- `factor_dma.bayes`
  Shared Bayesian/state-space sampling utilities.
- `factor_dma.dma`
  The main DMA workflows corresponding to `DMA_lag.m`, `DMA_lag11.m`, and `DMA_lag_train.m`.
- `factor_dma.benchmarks`
  Benchmark forecasting models.
- `factor_dma.cli`
  The CLI entry point.

## How To Run

The Python code expects a standard scientific Python environment. Dependencies are declared in:

- `python/requirements.txt`
- `python/requirements-dev.txt`
- `python/pyproject.toml`

Typical setup from the repository root:

```bash
cd python
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
cd python
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

You can then run the package either as a module or through the installed console script.

From `python/`:

```bash
python -m factor_dma dma --variant root
python -m factor_dma dma --variant train --horizon 6
python -m factor_dma dma --variant 11 --horizon 1
python -m factor_dma competing --target iop
python -m factor_dma ols-ar --target cpi --horizon 1 --lags 2
python -m factor_dma tvp-ar --target cpi --horizon 12
python -m factor_dma uc-sv --target iop --horizon 12
python -m factor_dma structural-breaks --target cpi --horizon 12
```

## Command Summary

- `python -m factor_dma dma --variant root`
  Runs the port of the main `DMA_lag.m` workflow.
- `python -m factor_dma dma --variant train`
  Runs the training/plotting-oriented DMA variant.
- `python -m factor_dma dma --variant 11`
  Runs the 11-block DMA variant.
- `python -m factor_dma competing`
  Runs the comparison script against recursive benchmarks.
- `python -m factor_dma ols-ar`
  Runs the recursive OLS AR benchmark.
- `python -m factor_dma tvp-ar`
  Runs the time-varying parameter AR benchmark.
- `python -m factor_dma uc-sv`
  Runs the unobserved-components stochastic-volatility benchmark.
- `python -m factor_dma structural-breaks`
  Runs the structural-break benchmark.

## Data Expectations

The Python runtime reads CSV files from `python/data/`, including:

- `python/data/uk_data.csv`
- `python/data/yearlab.csv`
- `python/data/names_x.csv`
- `python/data/names_x11.csv`
- `python/data/names_y.csv`
- `python/data/prices.csv`

These CSVs were generated from the original MATLAB source files. Normal Python use should not require touching `.mat` or `.dat` files.

If you need to regenerate the CSV exports from the archived MATLAB files, run:

```bash
python python/scripts/convert_mat_to_csv.py
```

## Important Notes

- The code was refactored for structure and readability, but it still follows the original forecasting logic closely.
- Some of the MATLAB benchmark scripts referenced hard-coded legacy output directories and older datasets not fully present in this repository. The Python refactor standardizes the available workflows around the data actually included here.
- The benchmark models are computationally expensive. The MCMC-based runners can take substantial time depending on settings.

## Recommended Entry Point

If you are new to the codebase, start with:

```bash
cd python
python -m factor_dma dma --variant root
```

Then read:

- `python/src/factor_dma/dma.py`
- `python/src/factor_dma/transforms.py`
- `python/src/factor_dma/data.py`

Those three files cover most of the core forecasting pipeline.
