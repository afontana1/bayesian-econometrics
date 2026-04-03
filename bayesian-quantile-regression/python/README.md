# Python Port

This directory contains a refactored Python port of the active MATLAB workflow in `../matlab/quantile_regression.m`.

## What was ported

- Latest-vintage data loading from `../matlab/data/ALL_DATA.xlsx`
- The stationarity transforms used by the original script
- Construction of the quantile-regression design matrix
- The Gibbs sampler for Bayesian quantile regression across quantiles `0.05` to `0.95`

## Layout

- `bqr/config.py`: explicit series metadata and transformation codes
- `bqr/data_loading.py`: workbook reader
- `bqr/transforms.py`: MATLAB helper ports
- `bqr/model.py`: regression data preparation and Gibbs sampler
- `run_quantile_regression.py`: command-line entry point

## Run

```bash
python python/run_quantile_regression.py --nsave 2000 --nburn 2000
```

For a quicker smoke test:

```bash
python python/run_quantile_regression.py --nsave 5 --nburn 5 --output python/output/smoke_test.npz
```

## Notes

- The workbook is the default data source because it can be read with the Python standard library plus `numpy`.
- The original MATLAB script loads `data.mat`, but in the observed execution path it only uses the latest vintage of each series. The Python port reconstructs that same path directly from the workbook.
- The workbook does not include transformation-code metadata, so `bqr/config.py` makes those codes explicit.
