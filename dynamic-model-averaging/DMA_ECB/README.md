# DMA ECB

This repository contains the original MATLAB ECB Dynamic Model Averaging example and a refactored Python port of the same workflow.

The code is based on:

Koop, G. and Korobilis, D. (2012). "Forecasting Inflation Using Dynamic Model Averaging", International Economic Review, 53, pp. 867-886.

## Repository Layout

- `matlab/`
  The preserved MATLAB implementation and the original source data files.
- `python/`
  The Python port, organized as a small package with separate modules for configuration, data preparation, model construction, priors, estimation, statistics, and plotting.

## What The Model Is Doing

The project forecasts euro-area inflation with a time-varying-parameter regression. Instead of fixing one predictor set for the entire sample, it considers many candidate models in parallel and lets their weights change over time.

At a high level:

1. The raw inflation and predictor series are loaded from `matlab/data_files`.
2. Each predictor is transformed into a stationary or approximately stationary form using transformation codes from the dataset.
3. The dependent variable is defined as a direct `h`-step-ahead inflation target rather than a one-step recursive target.
4. The regressor matrix is split into:
   - unrestricted regressors that always stay in the model
   - restricted regressors whose inclusion can change over time
5. Every subset of the restricted regressors is treated as a separate candidate model.
6. For each time period and each model:
   - coefficients are predicted forward using a forgetting-factor state evolution
   - a one-step predictive error is observed
   - the measurement variance is updated recursively
   - coefficients are updated with a Kalman-style step
   - the model gets a predictive likelihood score
7. Model probabilities are updated using those predictive likelihoods.
8. Forecasts are reported in two forms:
   - `DMA`: a weighted average across all models
   - `DMS` / best-model forecast: the single most probable model at each date

## Current Default Experiment

The Python defaults match the current MATLAB defaults:

- intercept included
- no lags of inflation
- no lags of exogenous predictors
- use only the "underlying monetary expansion" predictor block
- no auxiliary non-monetary predictors
- apply DMA only to exogenous predictors
- forecast horizon of 6 quarters

With those defaults, the Python DMA run evaluates 32 competing models because there are 5 restricted predictors and therefore `2^5 = 32` model combinations.

## Python Package Structure

The main Python modules are:

- [python/dma_ecb/config.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/config.py)
  Dataclass-based configuration objects for the DMA and single-model runs.
- [python/dma_ecb/preprocessing.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/preprocessing.py)
  Loads the raw data, applies transformations, creates lagged regressors, and partitions the design matrix into unrestricted and restricted blocks.
- [python/dma_ecb/model_space.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/model_space.py)
  Enumerates all candidate model combinations.
- [python/dma_ecb/priors.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/priors.py)
  Builds the initial coefficient priors, variance prior, and model-weight prior.
- [python/dma_ecb/dma.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/dma.py)
  Implements the full Dynamic Model Averaging recursion.
- [python/dma_ecb/single_model.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/single_model.py)
  Implements the simplified one-model TVP regression.
- [python/dma_ecb/plotting.py](/C:/Users/ajfon/Documents/Classes/projects/econometrics/dynamic-model-averaging/DMA_ECB/python/dma_ecb/plotting.py)
  Optional plotting helpers for inclusion probabilities.

## How To Run It

Requirements:

- Python 3.12+
- `numpy`
- `matplotlib` only if you want plots

Run the full Dynamic Model Averaging workflow:

```bash
cd python
python -m dma_ecb.cli dma
```

Run the one-model TVP demonstration:

```bash
cd python
python -m dma_ecb.cli single
```

## Interpreting The Output

The CLI prints a short JSON summary.

For `dma`:

- `t`: number of recursive forecast periods
- `k`: number of candidate models
- `dma_stats`: aggregate error metrics for the weighted DMA forecast
- `dms_stats`: aggregate error metrics for the best-model-per-period forecast
- `best_model_last`: index of the most probable model in the last period
- `max_prob_last`: that model's predicted probability in the last period

For `single`:

- `t`: number of recursive forecast periods
- `num_regressors`: number of regressors in the fixed model
- `last_prediction`: final one-step prediction from the single-model filter
- `last_variance`: final estimated measurement variance

## Running From Python Code

You can also import the package directly:

```python
from dma_ecb import DMAConfig, run_dma

results = run_dma(DMAConfig())
print(results.y_t_dma[:5])
print(results.prob_update.shape)
```

The result objects expose the raw arrays so you can inspect model probabilities, best-model paths, and forecasts programmatically.

## Notes

- The Python port reads the original `.dat` files directly and does not require MATLAB.
- The MATLAB code was moved under `matlab/` without redesign so it remains available as a reference implementation.
- Plotting is optional and only needed if you want visual inspection of inclusion probabilities.
