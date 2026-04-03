# Python Rewrite

This folder contains a structured Python rewrite of the original MATLAB codebase.

## Layout

- `causal_inference/core/`: shared numerical and data-loading utilities
- `causal_inference/applications/`: the three empirical example rewrites
- `causal_inference/main.py`: small CLI entry point

## Running

From the repository root:

```powershell
python -m python.causal_inference.main ajr
python -m python.causal_inference.main levitt
python -m python.causal_inference.main eminent-domain
python -m python.causal_inference.main eminent-domain-export
```

The rewrite uses only `numpy` and `mpmath` so it can run in this environment without adding heavier dependencies.

## Examples

The repository also includes runnable scripts in [`examples/`](../examples/README.md) showing:

- end-to-end application usage via `python.causal_inference.applications.*`
- direct dataset loading from `python.causal_inference.core.datasets`
- low-level IV estimation with `python.causal_inference.core.design.two_stage_least_squares`
- feasible post-lasso model selection with `python.causal_inference.core.lasso`
