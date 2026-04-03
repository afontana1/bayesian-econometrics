# Factor Models

This repository now has two clear halves:

- [`matlab/`](./matlab): the original MATLAB source preserved as the reference implementation.
- [`python/`](./python): the refactored Python library with reusable interfaces.

The Python package converts the original script-style repository into a library that analysts can run directly and modelers can extend safely. The design separates responsibilities across data loading, preprocessing, utilities, samplers, and model classes.

## Repository Layout

- [`matlab/Factor_Models`](./matlab/Factor_Models): original Bayesian factor-model and dynamic factor-model demos on synthetic data.
- [`matlab/FAVAR`](./matlab/FAVAR): original FAVAR implementation and macroeconomic dataset.
- [`python/src/factor_models`](./python/src/factor_models): reusable Python package.
- [`examples/`](./examples): runnable usage examples.

## Python Package Design

The Python package follows a layered structure intended to align with SOLID and GRASP principles:

- `data`: loads raw inputs and synthetic benchmark datasets.
- `preprocessing`: transforms macro data and extracts principal components.
- `utils`: contains focused linear algebra, VAR, and random-draw helpers.
- `sampling`: contains the simulation smoother used by latent-state models.
- `models`: exposes the public estimation APIs.

This keeps interfaces stable and narrow:

- Analysts interact with high-level model classes and dataset loaders.
- Modelers can reuse lower-level utilities without editing application scripts.
- Each module has a single primary responsibility.

## Implemented Algorithms

### Static Bayesian Factor Model

[`python/src/factor_models/models/static_factor.py`](./python/src/factor_models/models/static_factor.py) ports the logic from MATLAB `BFM.m`.

Model:

```text
X_t = Λ F_t + ε_t
ε_t ~ N(0, R), where R is diagonal
F_t ~ N(0, I)
```

Workflow:

1. Demean and standardize the data.
2. Initialize factors using principal components.
3. Impose the same loading-matrix identification used in the MATLAB code.
4. Run a Gibbs sampler that alternates between drawing factors and drawing loadings or variances.

### Dynamic Factor Model

[`python/src/factor_models/models/dynamic_factor.py`](./python/src/factor_models/models/dynamic_factor.py) ports `BAYES_DFM.m`.

Model:

```text
X_t = Λ F_t + ε_t
F_t = B(L) F_{t-1} + u_t
```

Workflow:

1. Initialize latent factors with principal components.
2. Estimate initial state dynamics with a VAR.
3. Sample latent factors with a forward-filter backward-sampler.
4. Draw transition parameters and state covariance.
5. Update measurement variances and retain posterior draws.

### FAVAR

[`python/src/factor_models/models/favar.py`](./python/src/factor_models/models/favar.py) ports the FAVAR workflow from `FAVAR.m`.

Model:

```text
[X_t, Y_t] = L [F_t, Y_t] + e_t
[F_t, Y_t] = Φ(L) [F_{t-1}, Y_{t-1}] + u_t
```

Capabilities:

- loads the original macro dataset from `matlab/FAVAR`
- applies Stock-Watson style transformations
- rotates principal-component factors for recursive identification
- estimates the FAVAR with Gibbs sampling
- computes posterior impulse-response quantiles

By default, the Python FAVAR class mirrors the current MATLAB script behavior and uses PCA factors. If you want latent factors drawn each iteration, set `use_pca_factors=False`.

## Installation

Create an environment and install the Python package in editable mode:

```bash
cd python
python -m pip install -e .
```

If your Python environment does not already include `setuptools`, install it first or use a direct source-path workflow while bootstrapping:

```bash
set PYTHONPATH=%CD%\python\src
python examples\static_factor_example.py
```

## Running Examples

From the repository root:

```bash
python -m pip install -e ./python
python examples/static_factor_example.py
python examples/dynamic_factor_example.py
python examples/favar_example.py
```

## Public API

High-level entry points:

- `factor_models.StaticBayesianFactorModel`
- `factor_models.DynamicFactorModel`
- `factor_models.FAVARModel`
- `factor_models.load_favar_dataset`
- `factor_models.generate_static_factor_data`
- `factor_models.generate_dynamic_factor_data`

Example:

```python
from factor_models import StaticBayesianFactorModel, StaticFactorModelConfig

model = StaticBayesianFactorModel(
    StaticFactorModelConfig(n_draws=1000, n_burn_in=300, thinning=2, n_factors=3, seed=123)
)
result = model.fit(observations)

print(result.loadings_mean)
print(result.noise_variance_mean)
```

## Notes on Parity

The refactor preserves the original functionality at the algorithm level:

- synthetic-data generators for the factor-model demos
- principal-component initialization
- Bayesian static factor model
- Bayesian dynamic factor model
- FAVAR data transforms and impulse responses

The code is intentionally reorganized so the algorithms are reusable as a library rather than being tied to script execution and shared global workspace state.
