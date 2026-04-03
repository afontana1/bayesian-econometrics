from panel_var.config import GibbsSamplingConfig, PanelVARSpec
from panel_var.experiments.pvar_prior import MonteCarloExperiment, default_prior_estimators


def main() -> None:
    spec = PanelVARSpec(n_cross_sections=3, n_variables_per_section=2, lags=1)
    sampling = GibbsSamplingConfig(saved_draws=200, burn_in=100, seed=42)
    estimators = default_prior_estimators(spec, sampling)
    experiment = MonteCarloExperiment(spec=spec, sampling=sampling, estimators=estimators, seed=42)
    summary = experiment.run(repetitions=5)
    for name, values in summary.mad.items():
        print(name, sum(values) / len(values))


if __name__ == "__main__":
    main()
