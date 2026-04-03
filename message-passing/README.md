# Message Passing Econometrics

This repository is organized into two top-level folders:

- `matlab/`: the original MATLAB replication package, preserved as-is.
- `python/`: a refactored Python rewrite with reusable interfaces for analysts and modelers.

The Python package is designed around a few principles:

- Analysts should be able to load data, run standard workflows, and compare models with minimal boilerplate.
- Modelers should be able to swap estimators, feature builders, and evaluation schemes without rewriting scripts.
- Core abstractions should separate concerns across data access, preprocessing, estimation, forecasting, and experiment orchestration.

The MATLAB code remains the source reference for the original research implementation. The Python package focuses on reusable structure and clear interfaces rather than a literal line-by-line port of every script.

See `examples/` for runnable Python usage examples from the repository root.
