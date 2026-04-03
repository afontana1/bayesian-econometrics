from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from factor_dma.benchmarks import (
        run_competing_forecasts,
        run_ols_recursive,
        run_structural_breaks,
        run_tvp_ar,
        run_uc_sv,
    )
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This example requires the FACTOR_DMA runtime dependencies. "
        "Install them with `pip install -e .` or `pip install -r requirements.txt`."
    ) from exc


def main() -> None:
    competing = run_competing_forecasts(target="iop", horizon=1)
    ols = run_ols_recursive(target="cpi", horizon=1, lags=2, forecast_replications=500)
    tvp = run_tvp_ar(target="cpi", horizon=12, nrep=20, nburn=10, nforerep=2)
    uc_sv = run_uc_sv(target="iop", horizon=12, nrep=20, nburn=10, nforerep=2)
    structural_breaks = run_structural_breaks(target="cpi", horizon=12, nrep=40, nburn=20, nforerep=2)

    payload = {
        "competing_forecasts": {
            "sample_size": int(len(competing["y_actual"])),
            "last_dma_forecast": float(competing["dma"][-1]),
            "last_random_walk_forecast": float(competing["random_walk"][-1]),
        },
        "ols_recursive": {
            "median_forecast": float(ols.median_forecast[0]),
            "actual": float(ols.actual[0]),
            "log_predictive_likelihood": float(ols.summary.log_predictive_likelihood[0]),
        },
        "tvp_ar": {
            "median_forecast": float(tvp.median_forecast[0]),
            "actual": float(tvp.actual[0]),
            "draws": int(tvp.forecast_draws.shape[0]),
        },
        "uc_sv": {
            "median_forecast": float(uc_sv.median_forecast[0]),
            "actual": float(uc_sv.actual[0]),
            "draws": int(uc_sv.forecast_draws.shape[0]),
        },
        "structural_breaks": {
            "median_forecast": float(structural_breaks.median_forecast[0]),
            "actual": float(structural_breaks.actual[0]),
            "draws": int(structural_breaks.forecast_draws.shape[0]),
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
