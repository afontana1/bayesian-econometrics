# Causal Inference Codebase

- `matlab/` contains the original MATLAB sources and data, preserving the old relative layout.
- `python/` contains the Python rewrite with shared econometrics utilities and runnable application entry points.

Run the Python examples from the repository root with:

```powershell
python -m python.causal_inference.main ajr
python -m python.causal_inference.main levitt
python -m python.causal_inference.main eminent-domain
python -m python.causal_inference.main eminent-domain-export
```
