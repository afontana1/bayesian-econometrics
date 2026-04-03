"""Example recursive forecasting run for the adaptive BVAR library."""

from pathlib import Path

from bvar import AdaptiveForecastExperiment, ForecastExperimentConfig, FredMDDataConfig, FredMDLoader, build_default_adaptive_suite


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_config = FredMDDataConfig(
        workbook_path=repo_root / "matlab" / "Adaptive_BVAR" / "data" / "FREDMD.xlsx",
        panel_size="MEDIUM",
    )
    dataset = FredMDLoader(data_config).load()

    experiment = AdaptiveForecastExperiment(
        models=build_default_adaptive_suite(lags=5, n_series=dataset.values.shape[1], standardize=True),
        config=ForecastExperimentConfig(
            lags=5,
            horizon=4,
            ndraws=1,
            forecast_start_date="1985-01-01",
            series_to_evaluate=(1, 2, 3, 4, 5, 6, 7),
        ),
    )
    result = experiment.run(dataset)

    for model_result in result.model_results:
        summary = model_result.msfe.mean(axis=0).mean(axis=0)
        print(model_result.name)
        print(summary)


if __name__ == "__main__":
    main()
