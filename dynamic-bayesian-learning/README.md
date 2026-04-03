# Dynamic Bayesian Learning Python Port

This directory contains a Python port of the original MATLAB implementation from `../matlab/`.

## Install

```bash
pip install -e ./python
```

## Run

```bash
dynamic-bayesian-learning
```

By default the CLI reads `.mat` files from `../matlab/bkks-files/CODE/Data_Store`.

## Notes

- The port keeps the original model structure: a time-varying-parameter Bayesian VAR with dynamic model selection.
- The Python code fixes one issue in the MATLAB script: the scale factor `cc` is treated as a real configuration parameter and defaults to `1.0`.
- Numerical differences versus MATLAB are possible because of linear algebra library differences and explicit SPD corrections.
