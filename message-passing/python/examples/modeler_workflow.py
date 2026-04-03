import numpy as np

from message_passing import ModelerAPI
from message_passing.estimators import AMPSparseBayesRegressor


def main() -> None:
    api = ModelerAPI()
    features = np.random.default_rng(0).normal(size=(200, 40))
    factors = api.standardized_factors(features, n_factors=5)
    target = factors[:, 0] + 0.1 * np.random.default_rng(1).normal(size=200)

    engine = api.make_walk_forward_engine(
        estimator_factory=AMPSparseBayesRegressor,
        initial_window=100,
    )
    report = engine.run(factors, target)
    print({"msfe": report.msfe, "mafe": report.mafe})


if __name__ == "__main__":
    main()
