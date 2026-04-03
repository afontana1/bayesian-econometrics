from synthetic_experiments.config import DataGenerationConfig, ExperimentConfig
from synthetic_experiments.experiment import run_experiment, summarize_results


def main() -> None:
    config = ExperimentConfig(
        n=100,
        p=300,
        nsave=1000,
        nburn=0,
        nsim=100,
        seed=123,
        data_generation=DataGenerationConfig(
            corr=0,
            rho=0.4,
            hetero=False,
            sigma=3.0,
            r2=0.4,
        ),
    )
    summary = run_experiment(config)
    print(summarize_results(summary))


if __name__ == "__main__":
    main()
