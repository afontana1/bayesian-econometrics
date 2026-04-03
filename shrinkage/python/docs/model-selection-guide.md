# Model Selection Guide

This guide is for analysts deciding which model family in `shrinkage` to use for a concrete problem.

## Overview

The package currently exposes three main native Python model groups:

- Bayesian shrinkage regression
- high-dimensional treatment-effect workflows
- time-varying parameter regression

It also exposes a MATLAB compatibility layer for preserved workflows that are not yet fully native in Python.

## 1. Use `BayesianLassoRegression` when

- your problem is a static linear regression
- you expect many coefficients to be small or near zero
- you want posterior uncertainty, not only penalized point estimates
- you want a direct Python analogue of the original MATLAB Bayesian lasso demo

Recommended when:

- `n` is moderate
- `p` is moderate to high
- sparse structure is plausible

Tradeoff:

- slower than a pure optimization-based lasso because it uses MCMC

API:

```python
from shrinkage import BayesianLassoRegression
```

## 2. Use `AdaptiveTPriorRegression` when

- your problem is a static linear regression
- you still want shrinkage, but you want heavier tails than the lasso prior
- you want large coefficients to be less constrained than under lasso-style shrinkage

Recommended when:

- some coefficients may be large and real rather than all being aggressively shrunk

Tradeoff:

- also MCMC-based, so runtime can be meaningful for larger problems

API:

```python
from shrinkage import AdaptiveTPriorRegression
```

## 3. Use `run_hdte_comparison` when

- you are studying treatment-effect estimation under high-dimensional controls
- you want a compact workflow rather than manually calling each selection method
- you want to compare naive lasso, post-lasso, and double post-selection on simulated data

Recommended when:

- your task is methodological comparison or simulation rather than one-off prediction

What it returns:

- treatment-effect estimates
- confidence interval for double post-selection
- variable-selection masks
- raw intermediate coefficient arrays

API:

```python
from shrinkage import HDTESimulationConfig, run_hdte_comparison
```

## 4. Use `naive_outcome_lasso` when

- you specifically want the treatment coefficient from an outcome lasso
- you want the treatment regressor left unpenalized
- you want the post-lasso refit as well

Recommended when:

- you want a simple variable-selection baseline

API:

```python
from shrinkage.hdte import naive_outcome_lasso
```

## 5. Use `double_post_selection` when

- omitted-variable risk is important
- controls may predict treatment even if they do not strongly predict outcome
- you want a more defensible treatment-effect specification after selection

Recommended when:

- the treatment-effect question matters more than predictive sparsity alone

API:

```python
from shrinkage.hdte import double_post_selection
```

## 6. Use `TVPLassoRegression` when

- your coefficients plausibly vary over time
- you want a relatively fast approximation to a TVP model
- you prefer penalized optimization to a full Gibbs sampler

Recommended when:

- you want a first-pass TVP estimate
- you need a simpler baseline before moving to stochastic-volatility MCMC

Tradeoff:

- it is not a full posterior state-space sampler
- uncertainty handling is much lighter than the Gibbs-based TVP model

API:

```python
from shrinkage import TVPLassoRegression
```

## 7. Use `KR1TVPRegression` when

- coefficients vary over time
- stochastic volatility matters
- you want posterior draws over the TVP coefficient path
- you want behavior closer to the original TVP MATLAB samplers

Recommended when:

- state uncertainty matters
- you want a more faithful Bayesian TVP treatment than lasso-only smoothing

Tradeoff:

- MCMC runtime is materially higher than `TVPLassoRegression`

API:

```python
from shrinkage import KR1TVPRegression
```

## 8. Use `MatlabScript` when

- the workflow you need is preserved in the repository but not yet fully ported
- you want access to the original MATLAB entry scripts by stable Python keys

Recommended when:

- you need repository-wide functionality now and can rely on MATLAB

Example:

```python
from shrinkage import MatlabScript

script = MatlabScript("tvp_shrinkage_lasso")
print(script.path)
```

## Practical Decision Rules

If the problem is:

- static sparse regression:
  - start with `BayesianLassoRegression`
- static sparse regression with heavier tails:
  - try `AdaptiveTPriorRegression`
- treatment-effect simulation or high-dimensional causal-selection comparison:
  - use `run_hdte_comparison`
- treatment-effect estimation with stronger selection discipline:
  - use `double_post_selection`
- time variation with a lighter-weight estimator:
  - use `TVPLassoRegression`
- time variation with stochastic volatility and posterior draws:
  - use `KR1TVPRegression`
- preserved but not yet fully native repository functionality:
  - use `MatlabScript`

## Current Limits

The following repository capabilities are still primarily MATLAB-backed:

- the Antonelli-style Bayesian HD confounding workflow
- the full BSS semiparametric selection workflow
- the full TVP inflation forecasting replication stack
- several additional TVP samplers and benchmark models

If you need one of those next, the recommended path is to keep using the preserved MATLAB workflow while continuing the native Python port.
