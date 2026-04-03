# Examples

These examples show how to use the Python API directly instead of going through
`python/run_quantile_regression.py`.

Run them from the repository root:

```bash
python examples/inspect_preprocessing.py
python examples/basic_fit.py
python examples/custom_quantiles.py
```

## Notes

- The repository is not packaged as an installable wheel, so each example adds
  `python/` to `sys.path` before importing `bqr`.
- The fit examples use small `nsave` and `nburn` values so they finish quickly.
- For research runs, increase `nsave` and `nburn` toward the defaults used by
  `python/run_quantile_regression.py`.
