# Python Rewrite

This package provides a refactored Python architecture for the original MATLAB replication code in `../matlab`.

## Audience

- Analysts: use high-level workflows in `message_passing.workflows`.
- Modelers: use lower-level contracts in `message_passing.estimators`, `message_passing.forecasting`, and `message_passing.features`.

## Structure

- `message_passing.data`: dataset loading and tabular wrappers
- `message_passing.preprocessing`: time-series transforms and scaling
- `message_passing.features`: factor extraction and design matrix construction
- `message_passing.estimators`: estimator interfaces and implementations
- `message_passing.forecasting`: walk-forward forecasting engine and metrics
- `message_passing.experiments`: synthetic and empirical experiment orchestration
- `message_passing.workflows`: opinionated analyst/modeler entry points

## Scope

The initial rewrite includes:

- static Monte Carlo regression experiments
- common macroeconomic transformations
- PCA-based factor extraction
- OLS, AMP sparse Bayesian learning, AMP spike-and-slab, and SSVS estimators
- reusable walk-forward forecasting infrastructure

The more specialized MATLAB state-space and time-varying parameter samplers are represented as extension points in the package design and can be added as concrete estimators without changing the analyst-facing APIs.
