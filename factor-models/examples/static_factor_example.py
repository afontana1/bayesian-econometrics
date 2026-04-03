"""Analyst-facing example for the static Bayesian factor model."""

from factor_models import StaticBayesianFactorModel, StaticFactorModelConfig, generate_static_factor_data


def main() -> None:
    synthetic = generate_static_factor_data(seed=7)
    model = StaticBayesianFactorModel(
        StaticFactorModelConfig(n_draws=600, n_burn_in=200, thinning=2, n_factors=3, seed=7)
    )
    result = model.fit(synthetic.observations)
    print("Posterior mean loadings shape:", result.loadings_mean.shape)
    print("Posterior mean factor shape:", result.factors_mean.shape)
    print("Posterior mean idiosyncratic variances:", result.noise_variance_mean.round(4))


if __name__ == "__main__":
    main()
