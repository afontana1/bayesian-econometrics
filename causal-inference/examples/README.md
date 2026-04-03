## Examples

These scripts show how to use the Python rewrite directly from the repository root.

Run them with:

```powershell
python examples\run_applications.py ajr
python examples\run_applications.py levitt
python examples\run_applications.py eminent-domain
python examples\run_applications.py eminent-domain-export
python examples\ajr_iv_from_core.py
python examples\load_datasets.py
python examples\post_lasso_synthetic.py
```

They use the same module boundaries as the package itself:

- `causal_inference.applications.*` for the end-to-end empirical examples
- `causal_inference.core.*` for reusable estimation helpers

Each script bootstraps `python/` onto `sys.path`, so you can run it from this checkout without installing the package first.
