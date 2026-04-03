## Examples

These scripts show the intended ways to use the Python rewrite from the repository root.

Run them with:

```powershell
python examples/analyst_quickstart.py
python examples/modeler_custom_pipeline.py
python examples/lower_level_components.py
```

Each script adds `python/src` to `sys.path`, so editable installation is not required.

Files:

- `analyst_quickstart.py`: high-level analyst workflows for estimator comparison and walk-forward forecasting.
- `modeler_custom_pipeline.py`: lower-level modeler workflow with factor extraction, a custom forecasting engine, and a custom Monte Carlo comparison.
- `lower_level_components.py`: direct use of preprocessing, feature engineering, and estimator primitives.
