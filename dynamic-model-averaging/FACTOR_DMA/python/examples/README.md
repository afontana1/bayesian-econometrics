# Examples

These examples show how to use the `factor_dma` Python port without going through the CLI.

Run them from the `FACTOR_DMA/python` directory:

```powershell
python examples\dma_example.py
python examples\benchmarks_example.py
```

If you want the package import to come from an installed environment instead of the local checkout:

```powershell
pip install -e .
```

## Files

- `dma_example.py`
  Runs one DMA configuration and prints forecast and model-probability summaries.
- `benchmarks_example.py`
  Runs the lightweight benchmark entry points and prints compact output for each model family.

The benchmark examples use reduced simulation counts where applicable so they finish faster than the full default runs.
