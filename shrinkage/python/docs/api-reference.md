# API Reference

This file summarizes the current public Python API for `shrinkage`.

## Top-Level Imports

```python
from shrinkage import (
    AdaptiveTPriorRegression,
    BayesianLassoRegression,
    HDTESimulationConfig,
    KR1TVPRegression,
    MatlabScript,
    TVPLassoRegression,
    available_scripts,
    generate_hdte_data,
    run_hdte_comparison,
)
```

## `shrinkage.bayes`

### `PosteriorSummary`

Returned by the shrinkage regression models.

Fields:

- `beta_mean`
- `sigma2_mean`
- `extras`

### `BayesianLassoRegression`

Main methods:

- `fit(x, y) -> PosteriorSummary`

Main constructor arguments:

- `nsave`
- `nburn`
- `r`
- `delta`
- `standardize_x`
- `demean_y`
- `seed`

### `AdaptiveTPriorRegression`

Main methods:

- `fit(x, y) -> PosteriorSummary`

Main constructor arguments:

- `nsave`
- `nburn`
- `rho`
- `ksi`
- `standardize_x`
- `demean_y`
- `seed`

## `shrinkage.hdte`

### `HDTESimulationConfig`

Simulation settings for the treatment-effect DGP.

Important fields:

- `n`
- `p`
- `corr`
- `htrs`
- `q`
- `r2_t`
- `r2_y`
- `sigma_x`
- `rho`
- `seed`

### `generate_hdte_data(config)`

Returns:

- `y`
- `treatment`
- `x`
- `ind_x`

### `NaiveOutcomeLassoResult`

Fields:

- `beta_naive`
- `beta_postselect`
- `selected`

### `naive_outcome_lasso(y, x, treatment, lambdas=None, folds=10)`

Returns:

- `NaiveOutcomeLassoResult`

### `double_post_selection(y, x, treatment, lambdas=None, folds=10)`

Returns:

- final OLS coefficient vector
- treatment-effect standard error

### `HDTEWorkflowResult`

Fields:

- `treatment_effects`
- `intervals`
- `selected_predictors`
- `raw`

### `run_hdte_comparison(config, lambdas=None, folds=10)`

Returns:

- `HDTEWorkflowResult`

## `shrinkage.tvp`

### `TVPPosterior`

Fields:

- `beta_mean`
- `sigma_mean`
- `extras`

### `TVPLassoRegression`

Main methods:

- `fit(y, x) -> TVPPosterior`

Main constructor arguments:

- `lambda_grid`

### `KR1TVPRegression`

Main methods:

- `fit(y, x) -> TVPPosterior`

Main constructor arguments:

- `ngibbs`
- `nburn`
- `prior`
- `seed`

## `shrinkage.forecasting`

### `InflationDataset`

Fields:

- `y`
- `z`
- `z_fore`
- `y_fore`
- `normalization`

### `load_dat_column(path)`

Loads a numeric series from a plain-text `.dat` file.

### `prepare_inflation_regression(target_path, predictors, tcode, horizon, lags)`

Returns:

- `InflationDataset`

## `shrinkage.compat`

### `available_scripts()`

Returns:

- dictionary mapping workflow keys to preserved MATLAB script paths

### `MatlabScript`

Main properties and methods:

- `path`
- `run(matlab_executable="matlab")`

Example:

```python
from shrinkage import MatlabScript, available_scripts

print(available_scripts())
script = MatlabScript("tvp_shrinkage_lasso")
print(script.path)
```

## Lower-Level Utility Modules

These are importable directly when needed:

- `shrinkage.core.random`
- `shrinkage.core.regression`
- `shrinkage.core.transforms`
- `shrinkage.tvp.utils`
- `shrinkage.tvp.stochastic_vol`

These modules are intended for advanced users extending the package rather than analysts using the high-level workflows only.
