# Python Port

This directory contains the refactored Python implementation of the ECB Dynamic Model Averaging example.

## Design

The port is organized as a small package instead of one large script:

- `dma_ecb/config.py`
  Experiment settings and defaults.
- `dma_ecb/io_utils.py`
  Dataset loading helpers.
- `dma_ecb/transforms.py`
  Time-series transformation and lagging utilities.
- `dma_ecb/preprocessing.py`
  Data loading, transformation, lag construction, and regressor partitioning.
- `dma_ecb/model_space.py`
  Candidate-model enumeration.
- `dma_ecb/priors.py`
  Initial prior construction.
- `dma_ecb/dma.py`
  Full Dynamic Model Averaging recursion and outputs.
- `dma_ecb/single_model.py`
  One-model TVP recursion.
- `dma_ecb/stats.py`
  Forecast evaluation metrics.
- `dma_ecb/plotting.py`
  Optional plotting helpers.
- `dma_ecb/cli.py`
  Thin command-line entry point.

## Model Mechanics

The full DMA run works as follows:

1. Read the original ECB data from `../matlab/data_files`.
2. Transform predictors according to the transformation codes distributed with the original dataset.
3. Construct the direct `h_fore`-ahead inflation target.
4. Split regressors into:
   - always-included regressors
   - regressors subject to model selection
5. Enumerate all subsets of the model-selection block.
6. For each time period and model:
   - predict coefficients forward
   - compute a one-step forecast error
   - update measurement variance
   - update coefficients
   - score the model with its predictive likelihood
7. Update model probabilities and form:
   - the DMA forecast, which averages over models
   - the DMS forecast, which takes the most probable single model

## Setup

Minimum dependency:

```bash
pip install numpy
```

Optional plotting:

```bash
pip install matplotlib
```

If you want editable installation from this directory:

```bash
pip install -e .
```

## Running

From this directory:

```bash
python -m dma_ecb.cli dma
python -m dma_ecb.cli single
```

## Examples

Runnable Python examples live in `examples/`:

```bash
python examples/api_example.py
python examples/single_model_example.py
```

## Using The API

```python
from dma_ecb import DMAConfig, SingleModelConfig, run_dma, run_single_model

dma_results = run_dma(DMAConfig())
single_results = run_single_model(SingleModelConfig())
```

Useful outputs from `dma_results`:

- `prob_pred`
- `prob_update`
- `y_t_dma`
- `y_t_best`
- `best_model`
- `model_index`
- `xnames`

## Plotting Example

```python
from dma_ecb import run_dma
from dma_ecb.plotting import plot_variable_probabilities

results = run_dma()
plot_variable_probabilities(results)
```

This requires `matplotlib`.
