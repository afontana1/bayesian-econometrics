# Stochastic Search VAR

This repository contains the original MATLAB implementation and a refactored Python library for Bayesian stochastic search variable selection in vector autoregressions.

The top-level PDF references are preserved:

- `George (2006) - Bayesian Stochastic Search for VAR Model Restrictions.pdf`
- `Program ssvs.pdf`

## Repository layout

```text
.
|-- George (2006) - Bayesian Stochastic Search for VAR Model Restrictions.pdf
|-- Program ssvs.pdf
|-- README.md
|-- examples/
|-- matlab/
`-- python/
```

- `matlab/` contains the original `.m` files unchanged in behavior.
- `python/ssvs_var/` contains the reusable library.
- `examples/` contains entry points for analysts and modelers.

## Algorithm overview

The implementation follows the Gibbs sampler structure from the original MATLAB scripts.

At each iteration the model:

1. Draws diagonal covariance precision terms from Gamma posteriors.
2. Draws upper-triangular covariance parameters from Normal posteriors.
3. Draws covariance restriction indicators from Bernoulli posteriors.
4. Draws stacked VAR coefficients from a multivariate Normal posterior.
5. Draws coefficient restriction indicators from Bernoulli posteriors.

The Python implementation keeps the same triangular `PSI` parameterization and MATLAB-style column-major coefficient stacking so the model remains comparable to the original code.

## Python library design

The Python code is organized for reuse rather than as a single script:

- `config.py` defines validated configuration objects for priors and sampling settings.
- `simulation.py` provides synthetic VAR data generators.
- `utils.py` handles lag construction and matrix helpers.
- `sampler.py` contains the `BayesianSSVSVAR` class and the Gibbs updates.
- `results.py` defines the `SSVSResult` object returned by `.fit(...)`.

This layout supports two workflows:

- Analysts can instantiate `BayesianSSVSVAR` and call `.fit(...)` directly.
- Modelers can swap priors, customize unrestricted regressors, or feed exogenous variables without editing internal sampler code.

## Installation

The Python package depends on NumPy.

```bash
python -m pip install numpy
```

Optionally install the package itself from the repository root:

```bash
python -m pip install -e .
```

## How to run

Run the analyst example:

```bash
python examples/analyst_workflow.py
```

Run the modeler example:

```bash
python examples/modeler_workflow.py
```

Import the library directly:

```python
from ssvs_var import BayesianSSVSVAR, RegressionPriorConfig, SamplerConfig

model = BayesianSSVSVAR(
    lags=1,
    include_constant=True,
    regression_prior=RegressionPriorConfig(unrestricted_regressor_indices=(0,)),
    sampler_config=SamplerConfig(nsave=500, nburn=500, thin=2, random_seed=42),
)
result = model.fit(data)
```

## Example outputs

The `SSVSResult` object exposes:

- posterior coefficient draws,
- posterior `PSI` draws,
- posterior mean coefficient and `PSI` matrices,
- coefficient inclusion probabilities,
- covariance inclusion probabilities.

## Legacy MATLAB code

The MATLAB implementation was moved into `matlab/` so it remains available for reference, comparison, and validation. No PDF files were removed or relocated away from the repository root.
