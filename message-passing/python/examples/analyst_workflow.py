from message_passing import AnalystAPI
from message_passing.experiments import MonteCarloConfig


def main() -> None:
    api = AnalystAPI()
    results = api.compare_regression_estimators(
        MonteCarloConfig(
            n_simulations=3,
            n_observations=50,
            n_predictors=40,
            n_relevant=2,
            random_state=0,
        )
    )
    for name, metrics in results.items():
        print(name, metrics)


if __name__ == "__main__":
    main()
