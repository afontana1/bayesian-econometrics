# Python Examples

These examples show the intended public usage of the Python package in `python/linear_regression/`.

Run them from the repository root:

```bash
python python/examples/basic_regression.py
python python/examples/compare_priors.py
python python/examples/skinny_gibbs_example.py
```

Files:

- `basic_regression.py`: smallest end-to-end use of `generate_regression_data`, `MCMCConfig`, `PriorKind`, and `BayesianRegressionSampler`
- `compare_priors.py`: loops over every `PriorKind` and prints posterior mean summaries
- `skinny_gibbs_example.py`: uses the separate `linear_regression.skinny_gibbs` API for the high-dimensional sampler

These examples follow the same import style as the existing `python/scripts/` entry points, so they work both after `pip install -e ./python` and when run directly from the repository checkout.
