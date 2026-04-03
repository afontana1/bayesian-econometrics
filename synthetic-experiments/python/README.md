# Python Rewrite

This directory contains a Python rewrite of the original MATLAB Monte Carlo study.

Entry point:

```bash
python run_experiment.py
```

Examples:

```bash
python examples/01_run_small_experiment.py
python examples/02_manual_workflow.py
```

The rewrite intentionally keeps dependencies minimal and only requires `numpy`.

Notes:

- The active Monte Carlo workflow from the MATLAB project is ported.
- Priors `1` through `4` are implemented because those are the priors used by `experiment.m`.
- Prior `3` keeps the same horseshoe-facing interface but uses a NumPy-only approximation of the slice update because `scipy` is not available in this environment.

Structure:

- `synthetic_experiments/config.py`: typed experiment and DGP configuration
- `synthetic_experiments/data_generation.py`: synthetic regression generator
- `synthetic_experiments/priors.py`: continuous shrinkage prior updates
- `synthetic_experiments/sampler.py`: Gibbs sampler and Gaussian coefficient draw
- `synthetic_experiments/selection.py`: post-MCMC two-means variable selection
- `synthetic_experiments/metrics.py`: simulation metrics
- `synthetic_experiments/experiment.py`: experiment orchestration
