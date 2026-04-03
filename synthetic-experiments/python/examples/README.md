## Examples

These scripts show the two intended usage layers of the Python rewrite:

- `01_run_small_experiment.py`: use the package-level API to configure and run a Monte Carlo study.
- `02_manual_workflow.py`: use the lower-level modules directly for data generation, posterior sampling, variable selection, and metric computation.

Run the examples from the `python/` directory:

```bash
python examples/01_run_small_experiment.py
python examples/02_manual_workflow.py
```

The examples add the local `python/` directory to `sys.path`, so they work from a source checkout without installation.
