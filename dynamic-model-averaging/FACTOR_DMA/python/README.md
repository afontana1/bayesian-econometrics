# Python Port

This directory contains the Python refactor of the original MATLAB code now stored under `../matlab/`.

## Design Goals

The refactor is organized around reusable modules instead of top-level scripts. The intent is:

- keep the original forecasting logic
- make the code readable and testable
- avoid repeated helper implementations across models
- provide a single CLI for running the main workflows
- use CSV runtime data instead of direct `.mat` or `.dat` access

## Package Layout

- `src/factor_dma/data.py`
  Loads the converted CSV datasets from `../data/`.
- `src/factor_dma/transforms.py`
  Implements MATLAB-compatible factor extraction, lag matrices, and target transformations.
- `src/factor_dma/stats.py`
  Small utility functions used across models.
- `src/factor_dma/bayes.py`
  Shared simulation and state-space routines such as Wishart draws and Carter-Kohn smoothers.
- `src/factor_dma/dma.py`
  The main dynamic model averaging workflows.
- `src/factor_dma/benchmarks.py`
  Benchmark models used for comparison.
- `src/factor_dma/cli.py`
  Command-line entry point.
- `scripts/convert_mat_to_csv.py`
  One-time conversion utility for the archived MATLAB source data.
- `data/`
  CSV files used by the Python runtime.

## What The Main DMA Workflow Does

The DMA pipeline is:

1. Load UK data from `../python/data/`.
2. Standardize the predictor matrix.
3. Split predictors into predefined economic blocks.
4. Extract one factor per block using principal components.
5. Build model combinations over blocks and their lags.
6. Keep AR terms and intercept as always-included regressors.
7. Run a recursive time-varying parameter update for every candidate model.
8. Update model probabilities from predictive likelihood.
9. Form the DMA forecast as the probability-weighted average across models.
10. Report forecast errors, best-model identity, factor inclusion probabilities, and expected model size.

## Data Format

Normal Python use is CSV-only. The package reads:

- `data/uk_data.csv`
- `data/yearlab.csv`
- `data/names_x.csv`
- `data/names_x11.csv`
- `data/names_y.csv`
- `data/prices.csv`

The archived MATLAB files remain in `../matlab/` only for provenance and regeneration.

If you ever need to regenerate the CSVs:

```bash
python scripts/convert_mat_to_csv.py
```

## Supported Commands

After installing dependencies, run commands from this directory.

### DMA variants

```bash
python -m factor_dma dma --variant root
python -m factor_dma dma --variant train --horizon 6
python -m factor_dma dma --variant 11 --horizon 1
```

- `root`
  Port of `matlab/DMA_lag.m`
- `train`
  Port of `matlab/DMA_lag_train.m`
- `11`
  Port of `matlab/DMA_lag11.m`

### Benchmark models

```bash
python -m factor_dma competing --target iop
python -m factor_dma ols-ar --target cpi --horizon 1 --lags 2
python -m factor_dma tvp-ar --target cpi --horizon 12
python -m factor_dma uc-sv --target iop --horizon 12
python -m factor_dma structural-breaks --target cpi --horizon 12
```

## Examples

Runnable Python examples live in `examples/`:

```bash
python examples/dma_example.py
python examples/benchmarks_example.py
```

## Installation

Runtime requirements are listed in:

- `requirements.txt`
- `pyproject.toml`

Development tools are listed in:

- `requirements-dev.txt`

Example setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Notes On Fidelity

The Python code is intended to preserve functionality, not to modernize the economics or change the modeling assumptions. It keeps:

- the original block definitions
- the direct multi-step target construction
- recursive estimation structure
- benchmark model families

Some benchmark paths and dataset references in the original MATLAB code were stale or hard-coded to old local directories. The Python port normalizes those into a single package rooted in this repository.

## Suggested Reading Order

If you want to understand or modify the code, read in this order:

1. `src/factor_dma/data.py`
2. `src/factor_dma/transforms.py`
3. `src/factor_dma/dma.py`
4. `src/factor_dma/bayes.py`
5. `src/factor_dma/benchmarks.py`
