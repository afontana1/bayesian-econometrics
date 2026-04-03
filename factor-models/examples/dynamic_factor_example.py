"""Modeler-facing example for the dynamic factor model."""

from factor_models import DynamicFactorModel, DynamicFactorModelConfig, generate_dynamic_factor_data


def main() -> None:
    synthetic = generate_dynamic_factor_data(seed=11)
    model = DynamicFactorModel(
        DynamicFactorModelConfig(n_draws=500, n_burn_in=200, thinning=2, n_factors=3, n_lags=1, seed=11)
    )
    result = model.fit(synthetic.observations)
    print("Transition mean shape:", result.transition_mean.shape)
    print("State covariance mean:")
    print(result.state_covariance_mean.round(4))


if __name__ == "__main__":
    main()
