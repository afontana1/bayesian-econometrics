# Compatibility And Functional Coverage

This repository is organized to avoid functional loss while the codebase transitions from MATLAB scripts to a reusable Python library.

## Guarantee

No original workflow has been removed.

- Every original MATLAB workflow remains available under `matlab/`.
- Reusable model families are exposed through the Python package under `python/src/bvar`.
- Workflows that are not yet fully generalized in Python are explicitly preserved in MATLAB rather than dropped.

This means there is no loss of repository capability, even where Python coverage is still partial for paper-specific replication harnesses.

## Coverage Model

There are three coverage states:

- `ported`
  - the workflow has a Python implementation or library interface.
- `partial`
  - the core reusable algorithm is available in Python, but some paper-specific wrappers, plots, or replication harnesses remain MATLAB-only.
- `preserved_in_matlab`
  - the original workflow remains intact in `matlab/` and can still be run there.

## Registry

The workflow registry is implemented in:

- `python/src/bvar/legacy.py`

It maps preserved MATLAB entry points to Python interfaces where available and can be checked programmatically.

## Verification

Use:

```bash
python examples/list_workflows.py
```

That script prints the workflow catalog and verifies that every registered MATLAB entry point still exists.
