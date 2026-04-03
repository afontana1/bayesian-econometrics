# Examples

These examples show the intended Python usage patterns for the `dynamic_bayesian_learning` package.

## Prerequisites

From the repository root:

```bash
pip install -e ./python
```

The package depends on `numpy` and `scipy`. The examples also work without an editable install because each script adds `python/src` to `sys.path`.

## Available Examples

- `run_pipeline.py`: run the full model with the default hyperparameter grid and print a compact summary.
- `custom_configuration.py`: override lags, burn-in, state covariance scale, and the hyperparameter grid for smaller experiments.
- `inspect_dataset_and_results.py`: inspect the loaded data and show how to access intermediate arrays from `PipelineResults`.

## Running

From the repository root:

```bash
python examples/run_pipeline.py
python examples/custom_configuration.py
python examples/inspect_dataset_and_results.py
```

All examples point explicitly at `matlab/bkks-files/CODE/Data_Store` inside this repository.
