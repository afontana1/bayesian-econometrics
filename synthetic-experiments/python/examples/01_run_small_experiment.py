from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synthetic_experiments import (  # noqa: E402
    DataGenerationConfig,
    ExperimentConfig,
    PriorKind,
    run_experiment,
    summarize_results,
)


def main() -> None:
    config = ExperimentConfig(
        n=80,
        p=60,
        nsave=200,
        nburn=50,
        nsim=3,
        seed=2026,
        priors=(
            PriorKind.STUDENT_T,
            PriorKind.LASSO,
        ),
        data_generation=DataGenerationConfig(
            corr=1,
            rho=0.4,
            hetero=False,
            sigma=3.0,
            r2=0.4,
        ),
    )

    summary = run_experiment(config)
    print("Configured experiment:")
    print(config)
    print()
    print("Average metrics across simulations:")
    print(summarize_results(summary))


if __name__ == "__main__":
    main()
