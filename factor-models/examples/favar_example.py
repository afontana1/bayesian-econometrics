"""Analyst-facing example for the FAVAR workflow."""

from pathlib import Path

from factor_models import FAVARConfig, FAVARModel, load_favar_dataset


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dataset = load_favar_dataset(repo_root / "matlab" / "FAVAR")
    model = FAVARModel(FAVARConfig(n_draws=300, n_burn_in=100, thinning=2, seed=21))
    result = model.fit(dataset)
    print("Variables:", result.variable_names[-3:])
    if result.impulse_response_quantiles is not None:
        print("Impulse response quantiles shape:", result.impulse_response_quantiles.shape)


if __name__ == "__main__":
    main()
