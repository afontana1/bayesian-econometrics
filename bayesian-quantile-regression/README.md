# Bayesian Quantile Regression Port

> The demo code below is estimating a Bayesian quantile regression similar to the one in my paper: 

> Korobilis, D. (2017). Quantile regression forecasts of inflation under model uncertainty, International Journal of Forecasting, 33, pp. 11-20.

> Note that the algorithm I used in my paper was based on the Gibbs sampler of Kozumi, H., and Kobayashi, G. (2011). Gibbs sampling methods for Bayesian quantile regression. Journal of Statistical Computation and Simulation, 81(11), 1565-1578. Their algorithm is based on the Generalized Inverse Gaussian distribution, for which it is not so computationally efficient to sample from. The demo code here provides a more efficient and stable algorithm that replicates Khare, K. and Hobert, J. P. (2012). Geometric ergodicity of the Gibbs sampler for Bayesian quantile regression. Journal of Multivariate Analysis, 112, 108-116. Their algorithm allows to sample from the simpler Inverse Gaussian generator.

> This is a demo code and I haven't added a variable selection prior as I did in my article above. For experienced users it should be trivial to convert the Normal prior for β(q) (where q is the quantile) into a spike and slab or other shrinkage prior (e.g. the double-exponential/Laplace prior that leads to lasso, is also trivial to adapt in this case). I do not provide any support for this code, it is only for training purposes for PhDs and other researchers willing to delve deeper into this algorithm.

This repository contains:

- `matlab/`: the original MATLAB code and bundled data files
- `python/`: a refactored Python port of the active MATLAB workflow
- `examples/`: direct Python API examples built on top of the refactored port

## What the code does

The original model estimates a Bayesian quantile regression for quarterly inflation using a Gibbs sampler.

At a high level, it:

1. Loads the macroeconomic dataset from the bundled data files.
2. Transforms each series to a stationary representation.
3. Uses CPI as the response variable and the remaining series as predictors.
4. Builds a regression design matrix with:
   - an intercept
   - the current CPI term
   - lagged CPI terms
   - the other macro predictors
5. Estimates the model separately for quantiles `0.05, 0.10, ..., 0.95`.
6. Stores posterior draws of the regression coefficients.

The Python port preserves that execution path, but restructures it into reusable modules instead of one MATLAB script.

## Repository layout

- `matlab/quantile_regression.m`: original MATLAB entry point
- `matlab/data/`: original data files
- `python/run_quantile_regression.py`: Python CLI entry point
- `python/bqr/data_loading.py`: dataset loading
- `python/bqr/transforms.py`: ports of the MATLAB transform helpers
- `python/bqr/model.py`: regression-data preparation and Gibbs sampler
- `python/bqr/config.py`: explicit series metadata and transformation codes

## Python requirements

The current port only requires `numpy`.

Install dependencies with:

```bash
pip install -r python/requirements.txt
```

## How to run in Python

From the repository root:

```bash
python python/run_quantile_regression.py
```

That uses the default dataset at `matlab/data/ALL_DATA.xlsx` and the default Gibbs settings:

- `nsave=2000`
- `nburn=2000`
- `lags=2`
- `nfore=1`

### Quick smoke test

For a faster run:

```bash
python python/run_quantile_regression.py --nsave 5 --nburn 5 --csv-output python/output/smoke_test.csv
```

### Using the `.mat` path

You can also point the script at `matlab/data/data.mat`:

```bash
python python/run_quantile_regression.py --data matlab/data/data.mat
```

In this port, a `.mat` input falls back to the sibling workbook `ALL_DATA.xlsx`, because the Python workflow is implemented against the workbook data path.

## Output

The script prints:

- the data source used
- the response variable
- the number of observations
- the number of predictors
- the quantiles estimated
- posterior mean coefficients for the median quantile

By default, it also saves a human-readable CSV:

- `python/output/posterior_mean_coefficients.csv`

That CSV contains one row per feature and one column per quantile coefficient.

If you want a plot, you can also request an SVG output:

```bash
python python/run_quantile_regression.py --plot-output python/output/median_coefficients.svg
```

If `--output` is provided, the script also saves a compressed `.npz` file containing the full posterior arrays:

- `beta_draws`
- `posterior_mean`
- `quantiles`
- `feature_names`
- `response_name`
- `response_dates`

Use `.npz` only if you need the raw posterior draws for further analysis. For normal inspection, the CSV or SVG output is the better option.

## Python API examples

If you want to use the module directly instead of the CLI wrapper, see:

- `examples/README.md`
- `examples/inspect_preprocessing.py`
- `examples/basic_fit.py`
- `examples/custom_quantiles.py`

## Notes

- The Python port is a refactor of the active MATLAB workflow, not a line-for-line translation of every file in `matlab/functions/`.
- The bundled workbook does not store the transformation-code metadata used by MATLAB, so those codes are defined explicitly in `python/bqr/config.py`.
- The full default sampler can take a while. Use a small `--nsave` and `--nburn` first if you just want to verify the setup.
