"""Example forecasting run using the BCVAR family style models."""

from pathlib import Path

from bvar import (
    BayesianARModel,
    CompressedTriangularVARModel,
    ForecastExperimentConfig,
    FredMDDataConfig,
    FredMDLoader,
    MinnesotaBVARModel,
    OLSVARModel,
    RecursiveForecastExperiment,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dataset = FredMDLoader(
        FredMDDataConfig(
            workbook_path=repo_root / "matlab" / "Adaptive_BVAR" / "data" / "FREDMD.xlsx",
            panel_size="MEDIUM",
        )
    ).load()

    models = [
        OLSVARModel(lags=4),
        BayesianARModel(lags=4),
        MinnesotaBVARModel(lags=4, standardize=True),
        CompressedTriangularVARModel(lags=4, n_projections=10, standardize=True),
    ]
    experiment = RecursiveForecastExperiment(
        models=models,
        config=ForecastExperimentConfig(
            lags=4,
            horizon=4,
            ndraws=1,
            forecast_start_date="1985-01-01",
            series_to_evaluate=(1, 2, 3, 4, 5, 6, 7),
        ),
    )
    result = experiment.run(dataset)
    for model_result in result.model_results:
        print(model_result.name, model_result.msfe.mean())


if __name__ == "__main__":
    main()
