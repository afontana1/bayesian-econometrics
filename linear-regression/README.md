# Bayesian Linear Regression Demos

This repository contains:

- `matlab/`: the original MATLAB implementation
- `python/`: a Python rewrite with a modular package structure

The codebase focuses on Bayesian linear regression for synthetic econometrics-style experiments, with an emphasis on shrinkage priors and spike-and-slab variable selection.

## Repository Layout

```text
.
|-- matlab/
|   |-- MONTE_CARLO_regression.m
|   |-- SkinnyGIBBS.m
|   `-- functions/
`-- python/
    |-- linear_regression/
    |   |-- bayes_regression.py
    |   |-- data_generation.py
    |   |-- math_utils.py
    |   |-- models.py
    |   |-- samplers.py
    |   |-- skinny_gibbs.py
    |   `-- priors/
    |-- examples/
    `-- scripts/
        |-- monte_carlo_regression.py
        `-- skinny_gibbs_demo.py
```

## What The Code Does

There are two main workflows.

### 1. Monte Carlo Regression Comparison

The Monte Carlo workflow generates synthetic regression data and estimates the same dataset under multiple Bayesian priors. The goal is to compare how different priors recover:

- the true regression coefficients
- the noise variance
- predictor inclusion probabilities for variable-selection priors

In Python, the entry point is `python/scripts/monte_carlo_regression.py`.

### 2. Skinny Gibbs Demo

The Skinny Gibbs workflow demonstrates a high-dimensional variable-selection algorithm on a regression with many predictors and only a small number of truly active variables.

In Python, the entry point is `python/scripts/skinny_gibbs_demo.py`.

## Algorithms

### Bayesian Regression Sampler

The general sampler in `python/linear_regression/bayes_regression.py` performs Gibbs sampling. For each iteration it:

1. samples the regression variance `sigma2`
2. samples the coefficient vector `beta`
3. updates prior-specific latent variables such as local variances, global shrinkage, inclusion indicators, and inclusion probabilities
4. stores posterior draws after burn-in

The prior family is selected through `PriorKind`, and the prior-specific update logic is delegated to strategy classes in `python/linear_regression/priors`.

### Supported Priors

The Python rewrite keeps the same set of priors as the MATLAB code:

- `1`: Student-t style normal-inverse-gamma shrinkage
- `2`: Bayesian lasso
- `3`: Horseshoe with slice-style updates
- `4`: Horseshoe mixture representation
- `5`: SSVS with fixed spike/slab variances
- `6`: SSVS with inverse-gamma slab variance updates
- `7`: SSVS with lasso-style slab updates
- `8`: spike-and-slab lasso style updates
- `9`: spike-and-slab horseshoe
- `10`: stochastic-search / Kuo-Mallick style variable selection

### Skinny Gibbs

The Skinny Gibbs implementation in `python/linear_regression/skinny_gibbs.py` is a separate sampler designed for high-dimensional model selection. It alternates between:

- updating active and inactive coefficients differently
- updating variable inclusion indicators
- updating the noise variance

This mirrors the dedicated MATLAB demo rather than reusing the more general regression sampler.

## Design Notes

The Python rewrite is organized around a few explicit responsibilities.

- `models.py`: shared configuration and result dataclasses
- `data_generation.py`: synthetic data generation only
- `samplers.py`: reusable low-level random sampling routines
- `priors/`: prior-specific behavior isolated behind a common interface
- `bayes_regression.py`: orchestration of the Gibbs sampler
- `skinny_gibbs.py`: the specialized high-dimensional demo
- `scripts/`: command-line entry points only

This keeps the CLI layer thin and prevents the prior logic from being tangled into the sampler loop.

## Installation

The Python rewrite currently depends on:

- Python 3.11+
- `numpy`

From the repository root:

```bash
pip install -e ./python
```

If you do not want an editable install, the scripts can still be run directly because they add the local package path at runtime.

## How To Run

From the repository root:

```bash
python python/scripts/monte_carlo_regression.py
python python/scripts/skinny_gibbs_demo.py
python python/examples/basic_regression.py
python python/examples/compare_priors.py
python python/examples/skinny_gibbs_example.py
```

The `python/examples/` folder contains smaller API-focused usage examples, while `python/scripts/` contains the original demo-style entry points.

### Useful Options

Monte Carlo script:

```bash
python python/scripts/monte_carlo_regression.py --seed 123 --n 500 --p 5 --nsave 2000 --nburn 1000 --progress-every 500
```

Skinny Gibbs script:

```bash
python python/scripts/skinny_gibbs_demo.py --seed 123 --sample-size 200 --predictors 2000 --nsave 2000 --nburn 2000 --progress-every 100
```

For a quick smoke test:

```bash
python python/scripts/monte_carlo_regression.py --nsave 5 --nburn 5 --progress-every 5
python python/scripts/skinny_gibbs_demo.py --predictors 100 --nsave 5 --nburn 5 --progress-every 5
```

## Output

The Monte Carlo script prints three arrays:

- posterior mean coefficients for each prior alongside the true coefficients
- posterior mean error variance for each prior
- posterior mean inclusion indicators for the variable-selection priors

The Skinny Gibbs script prints:

- the true coefficient vector
- the posterior mean of each coefficient

## Important Modeling Note

The original MATLAB `GenRegr` function contains a final overwrite that forces the true coefficient vector to be all zeros except for the first coefficient, which is set to `1`. The Python rewrite preserves that behavior by default via `preserve_matlab_single_signal=True` in `python/linear_regression/data_generation.py`.

If you want a more general sparse data-generating process, turn that option off in code.

## MATLAB Usage

The MATLAB code was preserved under `matlab/`. If you want to run the original version, start MATLAB in the repository root and run:

```matlab
run('matlab/MONTE_CARLO_regression.m')
run('matlab/SkinnyGIBBS.m')
```

## Code Reading Guide

If you want to understand the Python codebase efficiently, read it in this order:

1. `python/scripts/monte_carlo_regression.py`
2. `python/linear_regression/bayes_regression.py`
3. `python/linear_regression/priors/base.py`
4. `python/linear_regression/priors/continuous.py`
5. `python/linear_regression/priors/spike_and_slab.py`
6. `python/linear_regression/data_generation.py`
7. `python/linear_regression/skinny_gibbs.py`
