# shrinkage

Unified Python package for the MATLAB shrinkage repository.

This package is intended to turn the original collection of MATLAB research scripts into a modular, analyst-facing Python codebase while preserving the original source tree under [`../matlab`](../matlab). The Python layer consolidates repeated utilities, exposes reusable model classes and workflows, and keeps a compatibility bridge for preserved MATLAB scripts that are not yet fully ported.

## Goals

- preserve the original MATLAB code and data
- provide a unified Python API instead of script-only workflows
- consolidate duplicated utilities across subprojects
- make the models easier to read, configure, and extend
- keep the repository usable during a staged port rather than forcing an all-or-nothing rewrite

## Repository Layout

- `src/shrinkage`
  - Python package
- `../matlab`
  - preserved MATLAB source, data, and documentation
- `../examples`
  - runnable Python usage examples

Current Python package structure:

- `shrinkage.core`
  - shared transforms, linear regression helpers, and random draws
- `shrinkage.bayes`
  - Bayesian shrinkage regression models
- `shrinkage.hdte`
  - high-dimensional treatment-effect simulation and selection workflows
- `shrinkage.tvp`
  - time-varying parameter regression models
- `shrinkage.forecasting`
  - shared data preparation utilities for inflation/forecasting workflows
- `shrinkage.compat`
  - preserved MATLAB workflow registry and bridge

Additional package docs:

- `docs/model-selection-guide.md`
- `docs/api-reference.md`

## Installation

From the `python/` directory:

```bash
pip install -e .
```

The current package only declares `numpy` as a dependency because the native port so far is written to run in a minimal environment.

## Quick Start

### Bayesian Lasso

```python
import numpy as np
from shrinkage import BayesianLassoRegression

rng = np.random.default_rng(42)
x = rng.standard_normal((30, 40))
beta_true = np.zeros(40)
beta_true[[0, 1, 3, 6]] = [0.9, 1.1, 0.7, 0.8]
y = x @ beta_true + 0.5 * rng.standard_normal(30)

model = BayesianLassoRegression(nsave=1000, nburn=1000, seed=42)
posterior = model.fit(x, y)

print(posterior.beta_mean)
print(posterior.sigma2_mean)
```

### HDTE Workflow

```python
import numpy as np
from shrinkage import HDTESimulationConfig, run_hdte_comparison

result = run_hdte_comparison(
    HDTESimulationConfig(n=100, p=200, q=0.04, seed=42),
    lambdas=np.logspace(-3, 1, 20),
    folds=5,
)

print(result.treatment_effects)
print(result.intervals)
```

### TVP Models

```python
import numpy as np
from shrinkage import KR1TVPRegression, TVPLassoRegression

rng = np.random.default_rng(7)
x = rng.standard_normal((60, 3))
beta_t = np.cumsum(0.05 * rng.standard_normal((60, 3)), axis=0)
y = np.sum(x * beta_t, axis=1) + 0.2 * rng.standard_normal(60)

tvp_lasso = TVPLassoRegression().fit(y, x)
kr1 = KR1TVPRegression(ngibbs=500, nburn=100, seed=7).fit(y, x)
```

## Implemented Algorithms

The package currently contains native Python implementations for the following groups of algorithms.

### 1. Bayesian Shrinkage Regression

Module:

- `shrinkage.bayes`

Implemented models:

- `BayesianLassoRegression`
- `AdaptiveTPriorRegression`

MATLAB origins:

- `matlab/Bayes_shrinkage/Lasso.m`
- `matlab/Bayes_shrinkage/Adaptive_t_prior.m`

What these models do:

- estimate linear regressions with shrinkage priors on coefficients
- use Gibbs sampling to alternate between coefficient draws, local/global shrinkage updates, and variance updates
- produce posterior summaries rather than only point estimates

#### Bayesian Lasso

The Bayesian lasso places a Laplace-type shrinkage prior on regression coefficients via a scale-mixture representation. In the implementation here:

- coefficients are sampled from a Gaussian conditional posterior
- local variance terms are sampled from inverse-Gaussian conditionals
- the global shrinkage parameter is sampled from a Gamma conditional
- the regression variance is sampled from an inverse-Gamma conditional

This is useful when:

- you want coefficient shrinkage in moderately high-dimensional linear regressions
- you want posterior uncertainty, not only sparse point estimates
- you want behavior close to the original MATLAB teaching/demo workflow

#### Adaptive t Prior

This model replaces the lasso hierarchy with coefficient-specific heavy-tailed shrinkage using inverse-Gamma local scales. Relative to the lasso, it typically shrinks small coefficients strongly while allowing large signals to remain less constrained.

This is useful when:

- you expect sparse but non-negligible coefficients
- you want heavier tails than the Bayesian lasso prior

### 2. High-Dimensional Treatment Effect Workflows

Module:

- `shrinkage.hdte`

Implemented pieces:

- `generate_hdte_data`
- `naive_outcome_lasso`
- `double_post_selection`
- `run_hdte_comparison`

MATLAB origins:

- `matlab/BayesHDTE/genData.m`
- `matlab/BayesHDTE/FreqMethods/NaiveOutcomeLasso.m`
- `matlab/BayesHDTE/FreqMethods/DoublePostSelection.m`
- `matlab/BayesHDTE/main.m`

What these workflows do:

- simulate a treatment-effect design with strong confounders, weak confounders, instruments, and strong outcome predictors
- estimate treatment effects using variable-selection procedures
- compare estimators in a single workflow

#### Data-Generating Process

The HDTE simulator reproduces the structure of the MATLAB experiment:

- predictors can be uncorrelated or Toeplitz-correlated
- important predictors are partitioned into:
  - strong confounders
  - weak confounders
  - instruments
  - strong outcome predictors
- treatment and outcome signal strengths are scaled to target user-specified `R²` values
- both homoskedastic and heteroskedastic settings are supported

#### Naive Outcome Lasso

This procedure estimates a lasso regression of outcome on treatment plus controls while leaving the treatment coefficient unpenalized.

Intuition:

- penalize nuisance controls
- avoid shrinking the target treatment coefficient directly
- then inspect the treatment coefficient from that selected model

#### Post-Lasso

After naive outcome lasso selects controls, the workflow re-estimates the outcome equation by OLS on:

- intercept
- treatment
- selected controls

This reduces lasso shrinkage bias after selection.

#### Double Post Selection

Double post selection estimates two selection equations:

- outcome on controls
- treatment on controls

It then unions the selected control sets and runs a final OLS treatment-effect regression. This is useful because it protects against omitting variables that are important for the treatment equation but not selected from the outcome equation alone.

### 3. Time-Varying Parameter Regression

Module:

- `shrinkage.tvp`

Implemented models:

- `TVPLassoRegression`
- `KR1TVPRegression`

MATLAB origins:

- `matlab/Time-varying parameter models/functions/tvp_lasso.m`
- `matlab/Time-varying parameter models/MODELS/KR1.m`
- shared state-space helpers from the TVP MATLAB folders

#### TVP Lasso

This model rewrites the TVP regression in differenced state form and applies lasso shrinkage to the stacked state increments. The implementation:

- builds the SUR-style stacked design matrix
- builds the state-difference operator
- estimates penalized state increments with coordinate-descent lasso over a lambda grid
- reconstructs the time path of coefficients from the penalized increments

This is useful when:

- you want a fast sparse approximation to coefficient drift
- you want an alternative to full Gibbs sampling

#### KR1 TVP Regression

This is a Gibbs-sampling TVP regression with stochastic volatility and shrinkage on state innovations. The current implementation follows the core logic of the MATLAB `KR1` workflow:

- sample state innovations conditional on volatility and prior scales
- update shrinkage variances using a Student-t prior hierarchy
- update log-volatility with a Gaussian mixture approximation to `log(chi²)`
- save posterior draws of time-varying coefficients and volatility

The package currently exposes the Student-t version directly and includes partial horseshoe logic in the shared utilities.

### 4. Shared Forecasting Utilities

Module:

- `shrinkage.forecasting`

Implemented pieces:

- `transx`
- `yfcst`
- `mlag2`
- `standardize`
- `prepare_inflation_regression`

MATLAB origins:

- duplicated helper functions from `TVP_SHRINKAGE_LASSO`, `Replication_TVP`, and `BSS_WEB`

These utilities consolidate repeated logic for:

- transformation codes used in the original macro forecasting code
- lag construction
- standardization
- response-series construction for forecasting horizons

## API Overview

### Posterior-based Models

Models such as `BayesianLassoRegression`, `AdaptiveTPriorRegression`, and `KR1TVPRegression` expose a `fit(x, y)` or `fit(y, x)` method and return summary objects containing:

- posterior means
- posterior mean volatility when relevant
- raw stored draws in `extras`

### Workflow Functions

Workflow functions such as `run_hdte_comparison` return structured results with:

- point estimates
- intervals
- selection masks
- raw intermediate outputs

### Preserved MATLAB Access

The compatibility bridge exposes the original workflow scripts through:

```python
from shrinkage import MatlabScript, available_scripts

print(available_scripts())
script = MatlabScript("tvp_shrinkage_lasso")
print(script.path)
```

If MATLAB is installed and on `PATH`, `script.run()` can execute the preserved script directly.

## Examples

Runnable examples are available in [`../examples`](../examples):

- `bayesian_lasso.py`
- `hdte_workflow.py`
- `tvp_models.py`
- `matlab_bridge.py`

Run them from the repository root, for example:

```bash
python examples/bayesian_lasso.py
python examples/hdte_workflow.py
python examples/tvp_models.py
python examples/matlab_bridge.py
```

## Design Approach

The Python refactor is organized around shared responsibilities rather than copying MATLAB script boundaries one-for-one.

Examples:

- duplicated transformation helpers across MATLAB folders are consolidated into `shrinkage.core.transforms`
- repeated random-draw code is consolidated into `shrinkage.core.random`
- analyst-facing workflows return typed result objects rather than mutating global workspace state

This is meant to move the codebase toward:

- single responsibility
- explicit dependencies
- reusable model objects
- clearer separation between data preparation, estimation, and orchestration

## Mapping Back to MATLAB

The Python package is not a clean-room rewrite. It is a structured port of the MATLAB repository. The intention is that analysts can still trace each implementation back to the source material.

High-level mapping:

- Bayesian shrinkage demos
  - MATLAB: `matlab/Bayes_shrinkage`
  - Python: `shrinkage.bayes`
- HDTE simulation and selection workflows
  - MATLAB: `matlab/BayesHDTE`
  - Python: `shrinkage.hdte`
- TVP regression and helper infrastructure
  - MATLAB: `matlab/Time-varying parameter models`, `matlab/TVP_SHRINKAGE_LASSO`, `matlab/Replication_TVP`
  - Python: `shrinkage.tvp`, `shrinkage.forecasting`

## Current Port Status

Native Python implementations currently cover:

- shared transforms and helper utilities
- Bayesian lasso
- adaptive t-prior shrinkage regression
- HDTE simulation
- naive outcome lasso / post-lasso
- double post selection
- TVP lasso
- KR1 TVP regression

Still preserved primarily through the MATLAB tree and compatibility bridge:

- full BSS semiparametric selection workflow
- Antonelli-style HD confounding Gibbs workflow
- the full Belmonte / replication TVP inflation forecasting stack
- several alternative TVP samplers and competing benchmark models

That means functionality is preserved at the repository level, but not every MATLAB algorithm is yet a native Python class.

## Verification

The current package has been checked with:

- import validation
- `compileall` over `src`
- example execution for the added example scripts

## Practical Notes

- some workflows are MCMC-based and can be slow at research-scale settings
- example scripts use smaller dimensions than the original papers so they run quickly
- if you scale the models back up to the original MATLAB settings, expect materially longer runtimes

## Next Recommended Steps

If the goal is full native Python parity, the next porting priorities should be:

1. Antonelli/HDCofounding Bayesian workflow from `BayesHDTE`
2. BSS semiparametric selection workflow from `BSS_WEB`
3. full TVP inflation forecasting workflow from `TVP_SHRINKAGE_LASSO` and `Replication_TVP`
4. the additional KR2, CJ, and CK TVP samplers
