# Time-Varying Models

This repository is organized into three layers:

- `matlab/`: archival MATLAB source code, preserved as the original reference implementations.
- `python/`: a reusable Python library that ports the `TVP_VAR_SHRINK` implementation into a documented package.
- `examples/`: runnable example scripts that show analyst-oriented and modeler-oriented workflows.

The original reference papers remain at the repository root:

- `Primiceri (2005) Time Varying SVARs and Monetary Policy.pdf`
- `Koop et al (2009) On the evolution of the monetary policy transmission mechanism.pdf`

## What the Python library implements

The Python package focuses on the Primiceri-style time-varying parameter VAR with stochastic volatility and hierarchical shrinkage used in the original MATLAB `TVP_VAR_SHRINK` code.

The model is:

- Observation equation: `y_t = Z_t beta_t + eps_t`
- Coefficient decomposition: `beta_t = alpha + alpha_t`
- Coefficient state equation: `alpha_t = alpha_{t-1} + u_t`
- Structural covariance decomposition: `H_t = A_t^{-1} Sigma_t Sigma_t' A_t^{-1'}`
- Log-volatility state equation: `h_t = h_{t-1} + eta_t`

The Gibbs sampler alternates between:

1. Drawing the static coefficient vector `alpha`
2. Drawing its hierarchical shrinkage variances `tau^2`
3. Drawing the time-varying coefficient path `alpha_t`
4. Drawing the coefficient state covariance `Q`
5. Drawing the structural covariance states `A_t`
6. Drawing stochastic volatilities `h_t` and their innovation variances
7. Reconstructing the full reduced-form covariance `H_t`

## Repository layout

```text
.
|-- README.md
|-- matlab/
|   |-- TVP_VAR_SHRINK/
|   |-- TVP_VAR_CK/
|   |-- TVP_VAR_GCK/
|   |-- TVP_VAR_DK/
|   |-- TVP_FAVAR/
|   |-- LARGE_TVP_VAR/
|   `-- HierarchicalTVP_VAR/
|-- python/
|   |-- pyproject.toml
|   `-- src/tvpvar/
`-- examples/
```

## Design goals

The Python port is intentionally structured as a library rather than a script translation.

- Analyst-facing workflows use a single estimator class with sensible defaults.
- Modeler-facing workflows can swap priors, sampler settings, and covariance-update strategies through configuration objects.
- Data preparation, priors, state-space sampling, covariance sampling, and result packaging are kept separate to reduce coupling.

The package follows the spirit of SOLID and GRASP:

- Single responsibility: each module owns one part of the algorithm.
- Open/closed: prior choices are selected through enums and configuration rather than branching through ad hoc scripts.
- Dependency inversion: the main model depends on abstract configuration/data contracts, not on hard-coded file paths.
- High cohesion / low coupling: utilities, samplers, data loaders, and results live in distinct modules.

## Quick start

Create a virtual environment, install the package in editable mode, and run an example:

```bash
cd python
pip install -e .
cd ..
python examples/run_shrinkage_example.py
```

## Example workflows

### Analyst workflow

Use defaults and fit directly on a matrix of observations:

```python
from pathlib import Path
from tvpvar import SamplerConfig, TvpVarConfig, ShrinkageTvpVarModel
from tvpvar.data import load_korobilis_shrinkage_dataset

dataset = load_korobilis_shrinkage_dataset(
    Path("matlab/TVP_VAR_SHRINK/data/y2.dat"),
    start_row=44,
)

model = ShrinkageTvpVarModel(
    model_config=TvpVarConfig(lags=2),
    sampler_config=SamplerConfig(n_draws=1000, burn_in=500, thin=5, seed=123),
)
result = model.fit(dataset.values)
print(result.posterior_beta_mean.shape)
```

### Modeler workflow

Choose prior families and tune hyperparameters:

```python
from tvpvar import (
    QPriorChoice,
    SamplerConfig,
    ShrinkagePriorConfig,
    ShrinkageTvpVarModel,
    TvpVarConfig,
    VPriorChoice,
)

model = ShrinkageTvpVarModel(
    model_config=TvpVarConfig(lags=2),
    sampler_config=SamplerConfig(n_draws=2000, burn_in=1000, thin=10, seed=42),
    prior_config=ShrinkagePriorConfig(
        vprior=VPriorChoice.INVERSE_GAMMA,
        qprior=QPriorChoice.SHRINKAGE_FULL_IW,
        phi1=10.0,
        phi2=1.0,
        kappa1=8.0,
        kappa2=0.01,
    ),
)
```

## Package overview

- `tvpvar.config`: typed configuration objects and prior-choice enums.
- `tvpvar.data`: dataset loaders and lagged-design construction.
- `tvpvar.samplers.state_space`: reusable forward-filter backward-sampling utilities.
- `tvpvar.samplers.coefficients`: coefficient and shrinkage updates.
- `tvpvar.samplers.covariance`: structural covariance and stochastic-volatility updates.
- `tvpvar.models.shrinkage`: the high-level estimator class.
- `tvpvar.results`: posterior draw containers and summary helpers.

## Notes on functionality

The MATLAB source tree is preserved intact in `matlab/`. The Python library ports the `TVP_VAR_SHRINK` algorithm, including:

- inverse-gamma and Jeffreys priors for static coefficient shrinkage
- diagonal and full covariance updates for `Q`
- shrinkage and non-shrinkage `Q` updates
- Primiceri-style structural covariance decomposition
- stochastic volatility using the normal-mixture approximation to `log(chi^2)`
- structural impulse response analysis from saved posterior draws
- optional posterior impulse-response plotting through `TvpVarResult.plot_impulse_responses(...)`

The non-port MATLAB variants remain available as archival references for future extension of the Python package.
