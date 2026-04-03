"""Example use of the Kuo-Mallick VAR on the original text dataset."""

from pathlib import Path

from bvar import ForecastExperimentConfig, KuoMallickVARModel, NumericTextLoader, RecursiveForecastExperiment


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dataset = NumericTextLoader(
        path=repo_root / "matlab" / "VAR_VARIABLE_SELECTION" / "ydata.dat",
        start_date="1960-01-01",
        frequency="Q",
        prefix="macro",
    ).load()
    experiment = RecursiveForecastExperiment(
        models=[KuoMallickVARModel(lags=2, nsave=100, nburn=100)],
        config=ForecastExperimentConfig(
            lags=2,
            horizon=2,
            ndraws=1,
            forecast_start_date="1980-01-01",
            series_to_evaluate=(1, 2, 3),
        ),
    )
    result = experiment.run(dataset)
    for model_result in result.model_results:
        print(model_result.name, model_result.msfe.mean())


if __name__ == "__main__":
    main()
